from collections import deque
import logging
import math

import numpy as np

EPS = 1e-8

log = logging.getLogger(__name__)


class MCTS():
    """
    Handles the MCTS tree.
    Supports baseline single-threaded simulation and batch-parallel MCTS
    with optional virtual loss, explicit subtree pruning, and root Dirichlet noise.
    """

    def __init__(self, game, nnet, args):
        self.game = game
        self.nnet = nnet
        self.args = args
        self.Qsa = {}
        self.Nsa = {}
        self.Ns = {}
        self.Ps = {}
        self.Es = {}
        self.Vs = {}
        self.children = {}
        self.clean_Ps = {}
        self._noise_root_s = None
        self.last_parallel_stats = None
        self.last_policy_entropy = None

    def _apply_noise_to_prior(self, s):
        if s not in self.Ps or s not in self.Vs:
            return
        eps = self.args.get('dirichlet_epsilon', 0.25)
        alpha = self.args.get('dirichlet_alpha', 0.3)
        legal = [a for a, v in enumerate(self.Vs[s]) if v]
        if not legal:
            return
        noise = np.random.dirichlet([alpha] * len(legal))
        base = self.clean_Ps[s] if s in self.clean_Ps else self.Ps[s]
        noisy = (1.0 - eps) * np.asarray(base, dtype=np.float64).copy()
        for idx, a in enumerate(legal):
            noisy[a] += eps * noise[idx]
        total = np.sum(noisy)
        if total > 0:
            noisy /= total
        self.Ps[s] = noisy

    def _compute_entropy(self, probs):
        arr = np.asarray(probs, dtype=np.float64)
        arr = arr[arr > 0]
        if len(arr) == 0:
            return 0.0
        return float(-np.sum(arr * np.log(arr)))

    def getActionProb(self, canonicalBoard, temp=1):
        self.last_parallel_stats = None
        self.last_policy_entropy = None
        use_parallel = self.args.get('use_parallel_mcts', False)
        num_parallel = self.args.get('num_parallel', 1)

        root_s = self.game.stringRepresentation(canonicalBoard)
        if self.args.get('dirichlet_noise', False) and temp > 0:
            if root_s not in self.Es:
                self.Es[root_s] = self.game.getGameEnded(canonicalBoard, 1)
            if self.Es[root_s] == 0:
                if root_s in self.Ps and root_s in self.Vs:
                    self._apply_noise_to_prior(root_s)
                else:
                    self._noise_root_s = root_s

        if use_parallel and num_parallel > 1:
            self.search_parallel(canonicalBoard, num_parallel)
        else:
            for _ in range(self.args.numMCTSSims):
                self.search(canonicalBoard)

        s = self.game.stringRepresentation(canonicalBoard)
        counts = [
            self.Nsa[(s, a)] if (s, a) in self.Nsa else 0
            for a in range(self.game.getActionSize())
        ]

        if temp == 0:
            bestAs = np.array(np.argwhere(counts == np.max(counts))).flatten()
            bestA = np.random.choice(bestAs)
            probs = [0] * len(counts)
            probs[bestA] = 1
            self.last_policy_entropy = 0.0
            return probs

        counts = [x ** (1. / temp) for x in counts]
        counts_sum = float(sum(counts))
        probs = [x / counts_sum for x in counts]
        self.last_policy_entropy = self._compute_entropy(probs)
        return probs

    def search(self, canonicalBoard):
        s = self.game.stringRepresentation(canonicalBoard)

        if s not in self.Es:
            self.Es[s] = self.game.getGameEnded(canonicalBoard, 1)
        if self.Es[s] != 0:
            return -self.Es[s]

        if s not in self.Ps:
            self.Ps[s], v = self.nnet.predict(canonicalBoard)
            valids = self.game.getValidMoves(canonicalBoard, 1)
            self.Ps[s] = self.Ps[s] * valids
            sum_Ps_s = np.sum(self.Ps[s])
            if sum_Ps_s > 0:
                self.Ps[s] /= sum_Ps_s
            else:
                log.error("All valid moves were masked, doing a workaround.")
                self.Ps[s] = self.Ps[s] + valids
                self.Ps[s] /= np.sum(self.Ps[s])

            self.clean_Ps[s] = np.asarray(self.Ps[s], dtype=np.float64).copy()
            self.Vs[s] = valids
            self.Ns[s] = 0

            if self.args.get('dirichlet_noise', False) and self._noise_root_s == s:
                self._apply_noise_to_prior(s)
                self._noise_root_s = None

            return -v

        valids = self.Vs[s]
        cur_best = -float('inf')
        best_act = -1

        for a in range(self.game.getActionSize()):
            if valids[a]:
                if (s, a) in self.Qsa:
                    u = self.Qsa[(s, a)] + self.args.cpuct * self.Ps[s][a] * math.sqrt(self.Ns[s]) / (
                            1 + self.Nsa[(s, a)])
                else:
                    u = self.args.cpuct * self.Ps[s][a] * math.sqrt(self.Ns[s] + EPS)

                if u > cur_best:
                    cur_best = u
                    best_act = a

        a = best_act
        next_s, next_player = self.game.getNextState(canonicalBoard, 1, a)
        next_s = self.game.getCanonicalForm(next_s, next_player)
        self.children[(s, a)] = self.game.stringRepresentation(next_s)

        v = self.search(next_s)

        if (s, a) in self.Qsa:
            self.Qsa[(s, a)] = (self.Nsa[(s, a)] * self.Qsa[(s, a)] + v) / (self.Nsa[(s, a)] + 1)
            self.Nsa[(s, a)] += 1
        else:
            self.Qsa[(s, a)] = v
            self.Nsa[(s, a)] = 1

        self.Ns[s] += 1
        return -v

    def search_parallel(self, root_board, batch_size):
        total_sims = self.args.numMCTSSims
        done = 0
        use_vl = self.args.get('use_virtual_loss', True)

        root_s = self.game.stringRepresentation(root_board)
        if root_s not in self.Ps and root_s not in self.Es:
            self.search(root_board)
            done += 1
        elif root_s in self.Es and self.Es[root_s] != 0:
            self.last_parallel_stats = {
                'total_sims': 0,
                'batches': 0,
                'workers': 0,
                'unique_leaves': 0,
                'unique_leaf_ratio': 0.0,
                'duplicate_edge_ratio': 0.0,
            }
            return

        batches = 0
        total_workers = 0
        total_unique_leaves = 0
        total_edges = 0
        total_dup_edges = 0

        while done < total_sims:
            k = min(batch_size, total_sims - done)
            vNsa = {}
            vNs = {}

            workers = []
            leaf_boards = {}
            leaf_is_terminal = {}
            leaf_terminal_val = {}

            for _ in range(k):
                board = root_board
                path = []

                while True:
                    s = self.game.stringRepresentation(board)

                    if s not in self.Es:
                        self.Es[s] = self.game.getGameEnded(board, 1)

                    if self.Es[s] != 0:
                        leaf_is_terminal[s] = True
                        leaf_terminal_val[s] = self.Es[s]
                        workers.append((path, s, True))
                        break

                    if s not in self.Ps:
                        if s not in leaf_boards:
                            leaf_boards[s] = board.copy()
                        workers.append((path, s, False))
                        break

                    valids = self.Vs[s]
                    cur_best = -float('inf')
                    best_act = -1
                    ns_virtual = self.Ns[s] + (vNs.get(s, 0) if use_vl else 0)

                    for a in range(self.game.getActionSize()):
                        if valids[a]:
                            n_real = self.Nsa.get((s, a), 0)
                            vn = vNsa.get((s, a), 0) if use_vl else 0
                            n_tot = n_real + vn
                            q_real = self.Qsa.get((s, a), 0.0)

                            if n_tot > 0:
                                q_tot = (q_real * n_real + (-1.0) * vn) / n_tot
                            else:
                                q_tot = 0.0

                            u = q_tot + self.args.cpuct * self.Ps[s][a] * math.sqrt(ns_virtual + EPS) / (
                                    1 + n_tot)
                            if u > cur_best:
                                cur_best = u
                                best_act = a

                    a = best_act
                    path.append((s, a))

                    if use_vl:
                        vNsa[(s, a)] = vNsa.get((s, a), 0) + 1
                        vNs[s] = vNs.get(s, 0) + 1

                    next_s, next_player = self.game.getNextState(board, 1, a)
                    board = self.game.getCanonicalForm(next_s, next_player)
                    self.children[(s, a)] = self.game.stringRepresentation(board)

            batches += 1
            total_workers += len(workers)
            total_unique_leaves += len(set(w[1] for w in workers))

            edge_counts = {}
            for path, _, _ in workers:
                for edge in path:
                    edge_counts[edge] = edge_counts.get(edge, 0) + 1
            for c in edge_counts.values():
                total_edges += c
                if c > 1:
                    total_dup_edges += (c - 1)

            leaf_values = {}
            if leaf_boards:
                states = list(leaf_boards.keys())
                boards_arr = [leaf_boards[st] for st in states]
                pis, vs = self.nnet.predict_batch(boards_arr)

                for idx, st in enumerate(states):
                    b = leaf_boards[st]
                    pi = pis[idx]
                    v = float(vs[idx])
                    valids = self.game.getValidMoves(b, 1)
                    pi = pi * valids
                    sum_pi = np.sum(pi)
                    if sum_pi > 0:
                        pi = pi / sum_pi
                    else:
                        log.error("All valid moves were masked in parallel search, doing a workaround.")
                        pi = pi + valids
                        pi = pi / np.sum(pi)

                    self.Ps[st] = pi
                    self.clean_Ps[st] = np.asarray(pi, dtype=np.float64).copy()
                    self.Vs[st] = valids
                    self.Ns[st] = 0

                    if self.args.get('dirichlet_noise', False) and self._noise_root_s == st:
                        self._apply_noise_to_prior(st)
                        self._noise_root_s = None

                    leaf_values[st] = v

            for path, leaf_s, is_terminal in workers:
                if is_terminal:
                    v = -leaf_terminal_val[leaf_s]
                else:
                    v = -leaf_values[leaf_s]

                for (s, a) in reversed(path):
                    if (s, a) in self.Qsa:
                        self.Qsa[(s, a)] = (self.Nsa[(s, a)] * self.Qsa[(s, a)] + v) / (self.Nsa[(s, a)] + 1)
                        self.Nsa[(s, a)] += 1
                    else:
                        self.Qsa[(s, a)] = v
                        self.Nsa[(s, a)] = 1
                    self.Ns[s] += 1
                    v = -v

            done += k

        self.last_parallel_stats = {
            'total_sims': done,
            'batches': batches,
            'workers': total_workers,
            'unique_leaves': total_unique_leaves,
            'unique_leaf_ratio': round(total_unique_leaves / max(total_workers, 1), 4),
            'duplicate_edge_ratio': round(total_dup_edges / max(total_edges, 1), 4),
        }

    def clear_tree(self):
        self.Qsa.clear()
        self.Nsa.clear()
        self.Ns.clear()
        self.Ps.clear()
        self.Es.clear()
        self.Vs.clear()
        self.children.clear()
        self.clean_Ps.clear()
        self._noise_root_s = None

    def prune_to_subtree(self, root_board):
        root_s = self.game.stringRepresentation(root_board)

        if root_s not in self.Ps and root_s not in self.Es:
            self.clear_tree()
            return 0

        keep_states = {root_s}
        keep_edges = set()
        q = deque([root_s])

        while q:
            s = q.popleft()
            for a in range(self.game.getActionSize()):
                edge = (s, a)
                if edge in self.children:
                    ns = self.children[edge]
                    keep_edges.add(edge)
                    if ns not in keep_states:
                        keep_states.add(ns)
                        q.append(ns)

        self.Qsa = {k: v for k, v in self.Qsa.items() if k in keep_edges}
        self.Nsa = {k: v for k, v in self.Nsa.items() if k in keep_edges}
        self.children = {k: v for k, v in self.children.items() if k in keep_edges}

        self.Ns = {k: v for k, v in self.Ns.items() if k in keep_states}
        self.Ps = {k: v for k, v in self.Ps.items() if k in keep_states}
        self.Es = {k: v for k, v in self.Es.items() if k in keep_states}
        self.Vs = {k: v for k, v in self.Vs.items() if k in keep_states}
        self.clean_Ps = {k: v for k, v in self.clean_Ps.items() if k in keep_states}

        return len(keep_states)
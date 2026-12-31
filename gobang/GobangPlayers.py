import numpy as np


class RandomPlayer():
    def __init__(self, game):
        self.game = game

    def play(self, board):
        a = np.random.randint(self.game.getActionSize())
        valids = self.game.getValidMoves(board, 1)
        while valids[a] != 1:
            a = np.random.randint(self.game.getActionSize())
        return a


class HumanGobangPlayer():
    def __init__(self, game):
        self.game = game

    def play(self, board):
        valid = self.game.getValidMoves(board, 1)
        for i in range(len(valid)):
            if valid[i]:
                print(int(i / self.game.n), int(i % self.game.n))
        while True:
            a = input()
            x, y = [int(x) for x in a.split(' ')]
            a = self.game.n * x + y if x != -1 else self.game.n ** 2
            if valid[a]:
                break
            else:
                print('Invalid')
        return a


class GreedyGobangPlayer():
    def __init__(self, game):
        self.game = game

    def play(self, board):
        valids = self.game.getValidMoves(board, 1)
        candidates = []
        for a in range(self.game.getActionSize()):
            if valids[a] == 0:
                continue
            nextBoard, _ = self.game.getNextState(board, 1, a)
            score = self.game.getScore(nextBoard, 1)
            candidates += [(-score, a)]
        candidates.sort()
        return candidates[0][1]


class MinimaxGobangPlayer():
    """Negamax with alpha-beta pruning using heuristic getScore."""
    def __init__(self, game, depth=2):
        self.game = game
        self.depth = depth

    def play(self, board):
        _, best_a = self._negamax(board, self.depth, -float('inf'), float('inf'))
        if best_a is None:
            valids = self.game.getValidMoves(board, 1)
            best_a = int(np.argmax(valids))
        return best_a

    def _negamax(self, board, depth, alpha, beta):
        valids = self.game.getValidMoves(board, 1)
        legal = [a for a in range(self.game.getActionSize()) if valids[a]]
        if not legal:
            return 0.0, None

        scored = []
        for a in legal:
            nb, _ = self.game.getNextState(board, 1, a)
            scored.append((self.game.getScore(nb, 1), a, nb))
        scored.sort(key=lambda x: x[0], reverse=True)

        best_val = -float('inf')
        best_a = scored[0][1]

        for _, a, nb in scored:
            r = self.game.getGameEnded(nb, 1)
            if r != 0:
                if abs(r) < 1e-3:
                    val = 0.0
                elif r > 0:
                    val = 1e6 + depth
                else:
                    val = -1e6 - depth
            elif depth <= 1:
                val = float(self.game.getScore(nb, 1))
            else:
                nc = -nb  # next player's canonical board
                child_val, _ = self._negamax(nc, depth - 1, -beta, -alpha)
                val = -child_val

            if val > best_val:
                best_val = val
                best_a = a
            if best_val > alpha:
                alpha = best_val
            if alpha >= beta:
                break

        return best_val, best_a
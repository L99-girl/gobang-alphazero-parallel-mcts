import unittest

import numpy as np
import torch

from gobang.GobangGame import GobangGame
from gobang.GobangPlayers import RandomPlayer, GreedyGobangPlayer, MinimaxGobangPlayer
from gobang.pytorch.GobangNNet import GobangNNet
from gobang.pytorch.GobangResNNet import GobangResNNet
from gobang.pytorch.NNet import NNetWrapper
from gobang.pytorch.NNet import args as nnet_args
from MCTS import MCTS
from utils import dotdict


def make_small_args(parallel=False, num_parallel=4, sims=5, dirichlet=False):
    return dotdict({
        'numMCTSSims': sims,
        'cpuct': 1.0,
        'use_parallel_mcts': parallel,
        'num_parallel': num_parallel,
        'use_virtual_loss': True,
        'reuse_tree': True,
        'prune_tree': False,
        'dirichlet_noise': dirichlet,
        'dirichlet_alpha': 0.3,
        'dirichlet_epsilon': 0.25,
    })


class TestGameRules(unittest.TestCase):
    def setUp(self):
        self.game = GobangGame(6, 4)

    def test_win_four_directions(self):
        board = self.game.getInitBoard()
        for x in range(4):
            board[x][1] = 1
        self.assertGreater(self.game.getGameEnded(board, 1), 0.5)
        self.assertLess(self.game.getGameEnded(board, -1), -0.5)

        board = self.game.getInitBoard()
        for y in range(4):
            board[2][y] = -1
        self.assertGreater(self.game.getGameEnded(board, -1), 0.5)
        self.assertLess(self.game.getGameEnded(board, 1), -0.5)

        board = self.game.getInitBoard()
        for k in range(4):
            board[k][k] = 1
        self.assertGreater(self.game.getGameEnded(board, 1), 0.5)

        board = self.game.getInitBoard()
        for k in range(4):
            board[k][3 - k] = -1
        self.assertGreater(self.game.getGameEnded(board, -1), 0.5)

    def test_draw_full_board_no_four(self):
        # 4x4 棋盘配 5 连珠，不可能出现四方向连珠，满盘应为平局
        game_draw = GobangGame(4, 5)
        board = game_draw.getInitBoard()
        board = np.where(np.indices((4, 4)).sum(axis=0) % 2 == 0, 1, -1)
        r = game_draw.getGameEnded(board, 1)
        self.assertTrue(abs(r) < 1e-3)

    def test_valid_moves_initial_and_after_move(self):
        board = self.game.getInitBoard()
        valids = self.game.getValidMoves(board, 1)
        self.assertEqual(len(valids), 37)
        self.assertEqual(int(np.sum(valids)), 36)
        self.assertEqual(int(valids[-1]), 0)

        next_board, next_player = self.game.getNextState(board, 1, 0)
        self.assertEqual(next_player, -1)
        valids2 = self.game.getValidMoves(next_board, -1)
        self.assertEqual(int(np.sum(valids2)), 35)

    def test_symmetries(self):
        board = self.game.getInitBoard()
        pi = [1.0 / 37.0] * 37
        syms = self.game.getSymmetries(board, pi)
        self.assertEqual(len(syms), 8)
        for b, p in syms:
            self.assertEqual(b.shape, (6, 6))
            self.assertEqual(len(p), 37)

    def test_string_representation_bytes(self):
        board = self.game.getInitBoard()
        rep = self.game.stringRepresentation(board)
        self.assertIsInstance(rep, bytes)

    def test_score_heuristic(self):
        board = self.game.getInitBoard()
        self.assertEqual(self.game.getScore(board, 1), 0.0)
        board[0][0] = 1
        board[1][0] = 1
        board[2][0] = 1
        self.assertGreater(self.game.getScore(board, 1), self.game.getScore(board, -1))
        for k in range(4):
            board[k][2] = 1
        self.assertGreaterEqual(self.game.getScore(board, 1), 10000.0)


class TestCandidatePruning(unittest.TestCase):
    def test_empty_board_center_symmetry_even(self):
        game = GobangGame(8, 4, candidate_radius=1)
        board = game.getInitBoard()
        valids = game.getValidMoves(board, 1)
        self.assertEqual(int(np.sum(valids)), 4)
        for pos in [(3, 3), (3, 4), (4, 3), (4, 4)]:
            self.assertEqual(int(valids[8 * pos[0] + pos[1]]), 1)

    def test_empty_board_center_odd(self):
        game = GobangGame(9, 5, candidate_radius=1)
        board = game.getInitBoard()
        valids = game.getValidMoves(board, 1)
        self.assertEqual(int(np.sum(valids)), 1)
        self.assertEqual(int(valids[9 * 4 + 4]), 1)

    def test_radius_1_neighbors(self):
        game = GobangGame(8, 4, candidate_radius=1)
        board = game.getInitBoard()
        board[4][4] = 1
        valids = game.getValidMoves(board, 1)
        self.assertEqual(int(np.sum(valids)), 8)

    def test_radius_2_neighbors(self):
        game = GobangGame(8, 4, candidate_radius=2)
        board = game.getInitBoard()
        board[4][4] = 1
        valids = game.getValidMoves(board, 1)
        self.assertEqual(int(np.sum(valids)), 24)

    def test_radius_0_full(self):
        game = GobangGame(8, 4, candidate_radius=0)
        board = game.getInitBoard()
        valids = game.getValidMoves(board, 1)
        self.assertEqual(int(np.sum(valids)), 64)


class TestPlayers(unittest.TestCase):
    def setUp(self):
        self.game = GobangGame(6, 4)
        self.board = self.game.getInitBoard()

    def test_random_player_legal(self):
        a = RandomPlayer(self.game).play(self.board)
        valids = self.game.getValidMoves(self.board, 1)
        self.assertEqual(int(valids[a]), 1)

    def test_greedy_player_legal(self):
        a = GreedyGobangPlayer(self.game).play(self.board)
        valids = self.game.getValidMoves(self.board, 1)
        self.assertEqual(int(valids[a]), 1)

    def test_minimax_player_legal(self):
        a = MinimaxGobangPlayer(self.game, depth=1).play(self.board)
        valids = self.game.getValidMoves(self.board, 1)
        self.assertEqual(int(valids[a]), 1)


class TestNetworksAndMCTS(unittest.TestCase):
    def setUp(self):
        self.game = GobangGame(6, 4)
        self.board = self.game.getInitBoard()

    def test_predict_batch_consistency(self):
        old_arch = nnet_args.get('arch', 'base')
        nnet_args.arch = 'base'
        try:
            wrapper = NNetWrapper(self.game)
            pi_single, v_single = wrapper.predict(self.board)
            pis_batch, vs_batch = wrapper.predict_batch([self.board])
            self.assertTrue(np.allclose(pi_single, pis_batch[0], atol=1e-5))
            self.assertTrue(abs(v_single - float(vs_batch[0])) < 1e-5)
            self.assertEqual(len(pi_single), 37)
        finally:
            nnet_args.arch = old_arch

    def test_resnet_output_shape(self):
        res_args = dotdict({'res_channels': 56, 'res_hidden': 288, 'dropout': 0.3})
        model = GobangResNNet(self.game, res_args)
        model.eval()
        x = torch.FloatTensor(self.board).unsqueeze(0)
        with torch.no_grad():
            pi, v = model(x)
        self.assertEqual(pi.shape, (1, 37))
        self.assertEqual(v.shape, (1, 1))

    def test_parallel_mcts_virtual_loss_no_negative_counts(self):
        old_arch = nnet_args.get('arch', 'base')
        nnet_args.arch = 'base'
        try:
            wrapper = NNetWrapper(self.game)
            args = make_small_args(parallel=True, num_parallel=4, sims=6)
            mcts = MCTS(self.game, wrapper, args)
            probs = mcts.getActionProb(self.board, temp=1)
            self.assertEqual(len(probs), 37)
            self.assertAlmostEqual(sum(probs), 1.0, places=5)
            for v in mcts.Ns.values():
                self.assertGreaterEqual(v, 0)
            for v in mcts.Nsa.values():
                self.assertGreaterEqual(v, 0)
            for v in mcts.Qsa.values():
                self.assertTrue(np.isfinite(v))
            self.assertIsNotNone(mcts.last_parallel_stats)
        finally:
            nnet_args.arch = old_arch

    def test_mcts_prune_subtree(self):
        old_arch = nnet_args.get('arch', 'base')
        nnet_args.arch = 'base'
        try:
            wrapper = NNetWrapper(self.game)
            args = make_small_args(parallel=True, num_parallel=4, sims=6)
            mcts = MCTS(self.game, wrapper, args)
            probs = mcts.getActionProb(self.board, temp=1)
            action = int(np.argmax(probs))
            next_board, next_player = self.game.getNextState(self.board, 1, action)
            next_canonical = self.game.getCanonicalForm(next_board, next_player)
            kept = mcts.prune_to_subtree(next_canonical)
            self.assertGreaterEqual(kept, 1)
            root_s = self.game.stringRepresentation(next_canonical)
            self.assertIn(root_s, mcts.Ps)
        finally:
            nnet_args.arch = old_arch

    def test_dirichlet_noise_and_entropy(self):
        old_arch = nnet_args.get('arch', 'base')
        nnet_args.arch = 'base'
        try:
            wrapper = NNetWrapper(self.game)
            args = make_small_args(parallel=True, num_parallel=4, sims=6, dirichlet=True)
            mcts = MCTS(self.game, wrapper, args)
            probs = mcts.getActionProb(self.board, temp=1)
            self.assertEqual(len(probs), 37)
            self.assertAlmostEqual(sum(probs), 1.0, places=5)
            self.assertIsNotNone(mcts.last_policy_entropy)
            self.assertGreaterEqual(mcts.last_policy_entropy, 0.0)
        finally:
            nnet_args.arch = old_arch


class TestParamAlignment(unittest.TestCase):
    def test_resnet_params_within_10pct(self):
        game = GobangGame(6, 4)
        base = GobangNNet(game)
        res_args = dotdict({'res_channels': 56, 'res_hidden': 288, 'dropout': 0.3})
        res = GobangResNNet(game, res_args)
        base_n = sum(p.numel() for p in base.parameters())
        res_n = sum(p.numel() for p in res.parameters())
        diff_pct = abs(res_n - base_n) / base_n * 100.0
        self.assertLessEqual(diff_pct, 10.0)


if __name__ == '__main__':
    unittest.main()
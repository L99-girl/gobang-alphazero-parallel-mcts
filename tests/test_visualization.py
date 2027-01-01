import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from gobang.GobangGame import GobangGame
from gobang.pytorch.NNet import NNetWrapper as nn
from gobang.pytorch.NNet import args as nnet_args
from mcts_heatmap import (
    infer_model_meta,
    list_available_models,
    get_or_load_model,
    parse_move_string,
    run_mcts_analysis,
    render_board_and_heatmap,
)


class TestModelMetaAndParsing(unittest.TestCase):
    def test_infer_model_meta(self):
        m = infer_model_meta('baseline')
        self.assertEqual(m['arch'], 'base')
        self.assertEqual((m['board_size'], m['win_len'], m['candidate_radius']), (6, 4, 0))

        m = infer_model_meta('dir_res_k8')
        self.assertEqual(m['arch'], 'res')

        m = infer_model_meta('board8_r1_smoke')
        self.assertEqual((m['board_size'], m['win_len'], m['candidate_radius']), (8, 4, 1))

        m = infer_model_meta('board9_r2_smoke')
        self.assertEqual((m['board_size'], m['win_len'], m['candidate_radius']), (9, 5, 2))

    def test_list_available_models_has_fallback(self):
        models = list_available_models()
        self.assertIn('random_init_6x6', models)
        for name, meta in models.items():
            self.assertIn('arch', meta)
            self.assertIn('board_size', meta)
            self.assertIn('win_len', meta)
            self.assertIn('candidate_radius', meta)

    def test_get_or_load_random_fallback(self):
        game, nnet, meta, warning = get_or_load_model('random_init_6x6')
        self.assertEqual(game.getBoardSize(), (6, 6))
        self.assertIsNotNone(nnet)
        self.assertTrue(len(warning) > 0)

    def test_parse_move_string(self):
        self.assertEqual(parse_move_string('2,3', 6), 15)
        self.assertEqual(parse_move_string('0,0', 6), 0)
        self.assertEqual(parse_move_string('pass', 6), 36)
        self.assertIsNone(parse_move_string('bad', 6))
        self.assertIsNone(parse_move_string('6,0', 6))
        self.assertIsNone(parse_move_string(None, 6))


class TestHeatmapAnalysis(unittest.TestCase):
    def setUp(self):
        old_arch = nnet_args.get('arch', 'base')
        nnet_args.arch = 'base'
        nnet_args.num_channels = 64
        try:
            self.game = GobangGame(6, 4, 0)
            self.nnet = nn(self.game)
            self.board = self.game.getInitBoard()
        finally:
            nnet_args.arch = old_arch

    def test_analysis_6x6(self):
        analysis = run_mcts_analysis(
            self.game, self.nnet, self.board, 1,
            sims=5, parallel=True, num_parallel=2
        )
        self.assertIsNotNone(analysis)
        self.assertEqual(analysis['visits'].shape, (6, 6))
        self.assertEqual(analysis['priors'].shape, (6, 6))
        self.assertTrue(np.isfinite(analysis['root_value']))
        self.assertGreaterEqual(analysis['policy_entropy'], 0.0)
        self.assertGreaterEqual(analysis['top_action'], 0)
        self.assertLess(analysis['top_action'], 36)

    def test_analysis_candidate_pruning_8x8(self):
        old_arch = nnet_args.get('arch', 'base')
        nnet_args.arch = 'base'
        try:
            game8 = GobangGame(8, 4, 1)
            nnet8 = nn(game8)
            board = game8.getInitBoard()
            analysis = run_mcts_analysis(
                game8, nnet8, board, 1,
                sims=5, parallel=True, num_parallel=2
            )
            self.assertIsNotNone(analysis)
            self.assertEqual(analysis['visits'].shape, (8, 8))
            # 空棋盘 + r=1 只保留中心四格
            self.assertIn(analysis['top_action'], [8 * 3 + 3, 8 * 3 + 4, 8 * 4 + 3, 8 * 4 + 4])
        finally:
            nnet_args.arch = old_arch

    def test_render_board_and_heatmap(self):
        analysis = run_mcts_analysis(
            self.game, self.nnet, self.board, 1,
            sims=5, parallel=True, num_parallel=2
        )
        fig = render_board_and_heatmap(self.game, self.board, None, analysis)
        self.assertGreaterEqual(len(fig.axes), 2)
        plt.close(fig)

        fig_over = render_board_and_heatmap(self.game, self.board, None, None)
        self.assertGreaterEqual(len(fig_over.axes), 2)
        plt.close(fig_over)


if __name__ == '__main__':
    unittest.main()
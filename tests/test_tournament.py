import os
import shutil
import unittest

import numpy as np

from gobang.GobangGame import GobangGame
from tournament import (
    compute_elo,
    play_single_game,
    make_script_player,
    run_tournament,
)


class TestEloMath(unittest.TestCase):
    def test_elo_ordering_simple(self):
        players = ['a', 'b', 'c']
        pair_summaries = {
            ('a', 'b'): {'p1_wins': 10, 'p2_wins': 0, 'draws': 0},
            ('a', 'c'): {'p1_wins': 5, 'p2_wins': 5, 'draws': 0},
            ('b', 'c'): {'p1_wins': 0, 'p2_wins': 10, 'draws': 0},
        }
        elo = compute_elo(pair_summaries, players, k_factor=32.0, iterations=50)
        self.assertGreater(elo['a'], elo['b'])
        self.assertGreater(elo['c'], elo['b'])
        self.assertAlmostEqual(elo['a'], elo['c'], delta=25.0)
        mean_elo = sum(elo.values()) / 3.0
        self.assertAlmostEqual(mean_elo, 1500.0, delta=1.0)

    def test_elo_draws_and_missing_pairs(self):
        players = ['x', 'y', 'z']
        pair_summaries = {
            ('x', 'y'): {'p1_wins': 2, 'p2_wins': 2, 'draws': 2},
        }
        elo = compute_elo(pair_summaries, players, k_factor=32.0, iterations=20)
        self.assertIn('z', elo)
        self.assertEqual(set(elo.keys()), {'x', 'y', 'z'})


class TestSingleGameAndPlayers(unittest.TestCase):
    def test_random_vs_random_terminates(self):
        game = GobangGame(6, 4, 0)
        p1 = make_script_player('random', game)
        p2 = make_script_player('random', game)
        winner, turns = play_single_game(game, p1, p2, p1_first=True)
        self.assertIn(winner, ('p1', 'p2', 'draw'))
        self.assertGreaterEqual(turns, 1)
        self.assertLessEqual(turns, 37)

    def test_greedy_vs_random_legal(self):
        game = GobangGame(6, 4, 0)
        p1 = make_script_player('greedy', game)
        p2 = make_script_player('random', game)
        winner, turns = play_single_game(game, p1, p2, p1_first=False)
        self.assertIn(winner, ('p1', 'p2', 'draw'))


class TestTournamentPipeline(unittest.TestCase):
    def setUp(self):
        self.out_dir = './temp/test_tournament_out'
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

    def tearDown(self):
        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

    def test_tiny_tournament_random_init_and_script(self):
        data = run_tournament(
            board_size=6,
            win_len=4,
            candidate_radius=0,
            model_names=['random_init_a'],
            script_opponents=['random'],
            games_per_pair=2,
            sims=2,
            parallel=False,
            num_parallel=1,
            seed=42,
            out_dir=self.out_dir,
            save_plots=True,
            allow_random_init=True,
        )
        self.assertIn('ranking', data)
        self.assertEqual(len(data['ranking']), 2)
        self.assertIn('random_init_a', data['elo'])
        self.assertIn('random', data['elo'])
        self.assertTrue(os.path.isfile(os.path.join(self.out_dir, 'tournament.csv')))
        self.assertTrue(os.path.isfile(os.path.join(self.out_dir, 'tournament_elo.json')))
        self.assertTrue(os.path.isfile(os.path.join(self.out_dir, 'tournament_elo.md')))
        self.assertTrue(os.path.isfile(os.path.join(self.out_dir, 'curves', 'tournament_elo.png')))
        self.assertTrue(os.path.isfile(os.path.join(self.out_dir, 'curves', 'tournament_matrix.png')))


if __name__ == '__main__':
    unittest.main()
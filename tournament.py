import argparse
import csv
import itertools
import json
import os
import random
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from MCTS import MCTS
from gobang.GobangGame import GobangGame
from gobang.GobangPlayers import RandomPlayer, GreedyGobangPlayer, MinimaxGobangPlayer
from gobang.pytorch.NNet import NNetWrapper as nn
from gobang.pytorch.NNet import args as nnet_args
from utils import dotdict


class ModelPlayer:
    def __init__(self, game, nnet, sims=25, parallel=False, num_parallel=8):
        self.game = game
        self.nnet = nnet
        self.mcts_args = dotdict({
            'numMCTSSims': int(sims),
            'cpuct': 1.0,
            'use_parallel_mcts': bool(parallel and int(num_parallel) > 1),
            'num_parallel': int(num_parallel),
            'use_virtual_loss': True,
            'reuse_tree': True,
            'prune_tree': False,
            'dirichlet_noise': False,
            'dirichlet_alpha': 0.3,
            'dirichlet_epsilon': 0.25,
        })
        self.mcts = MCTS(game, nnet, self.mcts_args)

    def reset(self):
        self.mcts = MCTS(self.game, self.nnet, self.mcts_args)

    def __call__(self, canonical_board):
        probs = self.mcts.getActionProb(canonical_board, temp=0)
        return int(np.argmax(probs))


class ScriptPlayer:
    def __init__(self, play_fn):
        self.play_fn = play_fn

    def reset(self):
        pass

    def __call__(self, canonical_board):
        return int(self.play_fn(canonical_board))


def is_res_model(name):
    return 'res' in name.lower()


def build_nnet_for_model(game, model_name, allow_random_init=True, model_dir='./results/models'):
    nnet_args.arch = 'res' if is_res_model(model_name) else 'base'
    nnet_args.num_channels = 64
    nnet_args.res_channels = 56
    nnet_args.res_hidden = 288
    nnet_args.dropout = 0.3

    nnet = nn(game)
    path = os.path.join(model_dir, f'{model_name}.pth.tar')
    if os.path.isfile(path):
        nnet.load_checkpoint(model_dir, f'{model_name}.pth.tar')
        return nnet, False, ''
    if allow_random_init:
        return nnet, True, f'未找到 {path}，已使用随机初始化权重'
    raise FileNotFoundError(f'Model checkpoint not found: {path}')


def discover_models(model_dir='./results/models'):
    if not os.path.isdir(model_dir):
        return []
    names = []
    for f in sorted(os.listdir(model_dir)):
        if f.endswith('.pth.tar'):
            names.append(f[:-len('.pth.tar')])
    return names


def parse_csv_list(s):
    return [x.strip() for x in s.split(',') if x.strip()]


def make_script_player(name, game):
    lower = name.lower()
    if lower == 'random':
        return ScriptPlayer(RandomPlayer(game).play)
    if lower == 'greedy':
        return ScriptPlayer(GreedyGobangPlayer(game).play)
    if lower.startswith('minimax'):
        depth = 2
        if '_d' in lower:
            try:
                depth = int(lower.split('_d')[-1])
            except ValueError:
                depth = 2
        return ScriptPlayer(MinimaxGobangPlayer(game, depth=depth).play)
    raise ValueError(f'Unknown script opponent: {name}')


def play_single_game(game, p1, p2, p1_first, max_turns=None):
    n = game.getBoardSize()[0]
    if max_turns is None:
        max_turns = n * n + 5

    board = game.getInitBoard()
    player = 1
    turn = 0

    while True:
        canonical = game.getCanonicalForm(board, player)
        is_p1_turn = (turn % 2 == 0 and p1_first) or (turn % 2 == 1 and not p1_first)
        action = p1(canonical) if is_p1_turn else p2(canonical)

        mover = player
        board, next_player = game.getNextState(board, player, action)
        r = game.getGameEnded(board, mover)
        turn += 1

        if r != 0:
            if abs(r) < 1e-3:
                return 'draw', turn
            mover_won = r > 0
            if mover_won:
                return ('p1' if is_p1_turn else 'p2'), turn
            return ('p2' if is_p1_turn else 'p1'), turn

        if turn >= max_turns:
            return 'draw', turn

        player = next_player


def compute_elo(pair_summaries, players, k_factor=32.0, iterations=100):
    """
    pair_summaries: dict[(p1, p2)] -> {'p1_wins': int, 'p2_wins': int, 'draws': int}
    Returns dict[player] -> elo centered at 1500.
    """
    elo = {p: 1500.0 for p in players}

    for _ in range(iterations):
        for p1, p2 in itertools.combinations(players, 2):
            key = (p1, p2) if (p1, p2) in pair_summaries else (p2, p1)
            if key not in pair_summaries:
                continue
            s = pair_summaries[key]
            if key == (p1, p2):
                w1, w2, d = s['p1_wins'], s['p2_wins'], s['draws']
            else:
                w1, w2, d = s['p2_wins'], s['p1_wins'], s['draws']

            n = w1 + w2 + d
            if n == 0:
                continue
            score_p1 = w1 + 0.5 * d
            expected_p1 = 1.0 / (1.0 + 10.0 ** ((elo[p2] - elo[p1]) / 400.0))
            delta = k_factor * (score_p1 - n * expected_p1) / max(n, 1)
            elo[p1] += delta
            elo[p2] -= delta

        mean_elo = sum(elo.values()) / max(len(players), 1)
        for p in players:
            elo[p] += (1500.0 - mean_elo)

    return {p: round(elo[p], 1) for p in players}


def run_tournament(
    board_size=6,
    win_len=4,
    candidate_radius=0,
    model_names=None,
    script_opponents=None,
    games_per_pair=4,
    sims=25,
    parallel=False,
    num_parallel=8,
    seed=42,
    out_dir='./results',
    k_factor=32.0,
    allow_random_init=True,
    model_dir='./results/models',
    save_plots=True,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    game = GobangGame(board_size, win_len, candidate_radius)
    if games_per_pair < 2:
        games_per_pair = 2

    if model_names is None:
        model_names = []
    if script_opponents is None:
        script_opponents = []

    players = {}
    warnings = []

    for name in model_names:
        nnet, is_rand, warn = build_nnet_for_model(
            game, name, allow_random_init=allow_random_init, model_dir=model_dir
        )
        if warn:
            warnings.append(f'[model {name}] {warn}')
        players[name] = ModelPlayer(game, nnet, sims=sims, parallel=parallel, num_parallel=num_parallel)

    for name in script_opponents:
        players[name] = make_script_player(name, game)

    player_names = list(players.keys())
    if len(player_names) < 2:
        raise ValueError('Need at least 2 players for tournament.')

    pair_summaries = {pair: {'p1_wins': 0, 'p2_wins': 0, 'draws': 0}
                      for pair in itertools.combinations(player_names, 2)}
    game_rows = []
    game_id = 0

    t0 = time.time()
    for p1_name, p2_name in itertools.combinations(player_names, 2):
        p1 = players[p1_name]
        p2 = players[p2_name]

        for g_idx in range(games_per_pair):
            p1_first = (g_idx % 2 == 0)
            p1.reset()
            p2.reset()

            winner, turns = play_single_game(game, p1, p2, p1_first=p1_first)
            game_id += 1

            summary = pair_summaries[(p1_name, p2_name)]
            if winner == 'p1':
                summary['p1_wins'] += 1
            elif winner == 'p2':
                summary['p2_wins'] += 1
            else:
                summary['draws'] += 1

            game_rows.append({
                'game_id': game_id,
                'p1': p1_name,
                'p2': p2_name,
                'p1_first': int(p1_first),
                'winner': winner,
                'turns': turns,
            })

        print(f'[pair] {p1_name} vs {p2_name}: '
              f"p1_wins={pair_summaries[(p1_name, p2_name)]['p1_wins']} "
              f"p2_wins={pair_summaries[(p1_name, p2_name)]['p2_wins']} "
              f"draws={pair_summaries[(p1_name, p2_name)]['draws']}")

    elapsed = time.time() - t0
    elo = compute_elo(pair_summaries, player_names, k_factor=k_factor)

    stats = {p: {'games': 0, 'wins': 0, 'losses': 0, 'draws': 0} for p in player_names}
    for (p1_name, p2_name), s in pair_summaries.items():
        w1, w2, d = s['p1_wins'], s['p2_wins'], s['draws']
        stats[p1_name]['games'] += w1 + w2 + d
        stats[p2_name]['games'] += w1 + w2 + d

        stats[p1_name]['wins'] += w1
        stats[p1_name]['losses'] += w2
        stats[p1_name]['draws'] += d

        stats[p2_name]['wins'] += w2
        stats[p2_name]['losses'] += w1
        stats[p2_name]['draws'] += d

    for p in player_names:
        g = stats[p]['games']
        stats[p]['win_rate'] = round(stats[p]['wins'] / g, 4) if g > 0 else 0.0

    ranking = sorted(player_names, key=lambda p: (-elo[p], -stats[p]['win_rate'], p))

    os.makedirs(out_dir, exist_ok=True)
    curves_dir = os.path.join(out_dir, 'curves')
    os.makedirs(curves_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, 'tournament.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['game_id', 'p1', 'p2', 'p1_first', 'winner', 'turns'])
        writer.writeheader()
        writer.writerows(game_rows)

    json_data = {
        'config': {
            'board_size': board_size,
            'win_len': win_len,
            'candidate_radius': candidate_radius,
            'games_per_pair': games_per_pair,
            'sims': sims,
            'parallel': parallel,
            'num_parallel': num_parallel,
            'seed': seed,
            'elapsed_sec': round(elapsed, 2),
            'k_factor': k_factor,
        },
        'warnings': warnings,
        'players': player_names,
        'elo': elo,
        'ranking': ranking,
        'stats': stats,
        'pair_summaries': {f'{a} vs {b}': v for (a, b), v in pair_summaries.items()},
    }

    json_path = os.path.join(out_dir, 'tournament_elo.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    md_lines = [
        '# Tournament Elo Ranking',
        '',
        f"Config: {board_size}x{board_size}, win={win_len}, radius={candidate_radius}, "
        f"games_per_pair={games_per_pair}, sims={sims}, k={num_parallel if parallel else 1}, seed={seed}",
        '',
        '| Rank | Player | Elo | Games | Wins | Losses | Draws | Win Rate |',
        '|---:|---|---:|---:|---:|---:|---:|---:|',
    ]
    for idx, p in enumerate(ranking, 1):
        st = stats[p]
        md_lines.append(
            f"| {idx} | {p} | {elo[p]:.1f} | {st['games']} | {st['wins']} | "
            f"{st['losses']} | {st['draws']} | {st['win_rate']:.4f} |"
        )

    md_lines += ['', '## Pairwise Results (p1_wins - p2_wins - draws)', '']
    md_lines.append('| Pair | Result |')
    md_lines.append('|---|---|')
    for (a, b), s in pair_summaries.items():
        md_lines.append(
            f"| {a} vs {b} | {s['p1_wins']} - {s['p2_wins']} - {s['draws']} |"
        )

    if warnings:
        md_lines += ['', '## Warnings', '']
        for w in warnings:
            md_lines.append(f'- {w}')

    md_path = os.path.join(out_dir, 'tournament_elo.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines) + '\n')

    if save_plots:
        elo_path = os.path.join(curves_dir, 'tournament_elo.png')
        plt.figure(figsize=(max(6, 1.2 * len(ranking)), 4.5))
        sorted_elos = [elo[p] for p in ranking]
        plt.bar(ranking, sorted_elos, color='tab:blue')
        plt.axhline(1500, color='gray', linestyle='--', linewidth=1)
        plt.ylabel('Elo')
        plt.title('Tournament Elo Ranking')
        plt.xticks(rotation=30, ha='right')
        plt.tight_layout()
        plt.savefig(elo_path, dpi=150)
        plt.close()

        matrix_path = os.path.join(curves_dir, 'tournament_matrix.png')
        n_p = len(player_names)
        mat = np.zeros((n_p, n_p), dtype=np.float64)
        for i, a in enumerate(player_names):
            for j, b in enumerate(player_names):
                if i == j:
                    mat[i, j] = np.nan
                    continue
                key = (a, b) if (a, b) in pair_summaries else (b, a)
                s = pair_summaries.get(key)
                if not s:
                    mat[i, j] = 0.0
                    continue
                if key == (a, b):
                    wins_a, wins_b, d = s['p1_wins'], s['p2_wins'], s['draws']
                else:
                    wins_a, wins_b, d = s['p2_wins'], s['p1_wins'], s['draws']
                total = wins_a + wins_b + d
                mat[i, j] = (wins_a + 0.5 * d) / total if total > 0 else 0.5

        plt.figure(figsize=(max(5, 0.8 * n_p + 2), max(4, 0.8 * n_p + 1)))
        im = plt.imshow(mat, vmin=0.0, vmax=1.0, cmap='RdYlGn')
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.xticks(range(n_p), player_names, rotation=35, ha='right')
        plt.yticks(range(n_p), player_names)
        plt.title('Pairwise Score Matrix (row vs col)')
        for i in range(n_p):
            for j in range(n_p):
                if i != j:
                    plt.text(j, i, f'{mat[i, j]:.2f}', ha='center', va='center', fontsize=8)
        plt.tight_layout()
        plt.savefig(matrix_path, dpi=150)
        plt.close()

    return json_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--board_size', type=int, default=6)
    parser.add_argument('--win_len', type=int, default=4)
    parser.add_argument('--candidate_radius', type=int, default=0)
    parser.add_argument('--models', type=str, default='auto',
                        help='comma-separated model names, or "auto" to discover results/models/*.pth.tar')
    parser.add_argument('--script_opponents', type=str, default='random,greedy,minimax_d2')
    parser.add_argument('--games', type=int, default=4, help='games per pair (even recommended)')
    parser.add_argument('--sims', type=int, default=25)
    parser.add_argument('--parallel', action='store_true')
    parser.add_argument('--num_parallel', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--k_factor', type=float, default=32.0)
    parser.add_argument('--out_dir', type=str, default='./results')
    parser.add_argument('--no_plots', action='store_true')
    parser.add_argument('--allow_random_init', action='store_true', default=True)
    cli = parser.parse_args()

    model_names = []
    if cli.models.strip().lower() == 'auto':
        discovered = discover_models()
        # 过滤明显不匹配当前棋盘的模型名
        for name in discovered:
            lower = name.lower()
            if 'board8' in lower and cli.board_size != 8:
                continue
            if 'board9' in lower and cli.board_size != 9:
                continue
            model_names.append(name)
        if not model_names:
            model_names = ['random_init_a', 'random_init_b']
    else:
        model_names = parse_csv_list(cli.models)

    script_opponents = parse_csv_list(cli.script_opponents)
    if len(model_names) + len(script_opponents) < 2:
        script_opponents = list(set(script_opponents + ['random']))

    data = run_tournament(
        board_size=cli.board_size,
        win_len=cli.win_len,
        candidate_radius=cli.candidate_radius,
        model_names=model_names,
        script_opponents=script_opponents,
        games_per_pair=cli.games,
        sims=cli.sims,
        parallel=cli.parallel,
        num_parallel=cli.num_parallel,
        seed=cli.seed,
        out_dir=cli.out_dir,
        k_factor=cli.k_factor,
        allow_random_init=cli.allow_random_init,
        save_plots=not cli.no_plots,
    )

    print(f"Tournament finished in {data['config']['elapsed_sec']}s.")
    print('Ranking:')
    for p in data['ranking']:
        print(f"  {p}: Elo={data['elo'][p]}, stats={data['stats'][p]}")
    print(f"Saved {os.path.join(cli.out_dir, 'tournament_elo.md')} and JSON/CSV.")


if __name__ == '__main__':
    main()
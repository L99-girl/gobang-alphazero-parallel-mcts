import argparse
import csv
import json
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from gobang.GobangGame import GobangGame
from gobang.pytorch.NNet import NNetWrapper as nn
from gobang.pytorch.NNet import args as nnet_args
from MCTS import MCTS
from utils import dotdict


def make_midgame_board(game):
    b = game.getInitBoard()
    n = game.getBoardSize()[0]
    mid = n // 2
    b[mid][mid] = 1
    b[mid + 1][mid + 1] = -1
    b[mid + 1][mid] = 1
    b[mid][mid + 1] = -1
    return b


def distribution_overlap(p, q):
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return float(1.0 - 0.5 * np.sum(np.abs(p - q)))


def run_config(game, nnet, board, sims, repeats):
    args = dotdict({
        'numMCTSSims': sims,
        'cpuct': 1.0,
        'use_parallel_mcts': True,
        'num_parallel': 8,
        'use_virtual_loss': True,
    })
    valids = game.getValidMoves(board, 1)
    valid_count = int(np.sum(valids))

    times = []
    probs_list = []
    stats_list = []
    for _ in range(repeats):
        mcts = MCTS(game, nnet, args)
        t0 = time.perf_counter()
        probs = mcts.getActionProb(board, temp=1)
        dt = (time.perf_counter() - t0) * 1000.0
        times.append(dt)
        probs_list.append(np.asarray(probs, dtype=np.float64))
        if mcts.last_parallel_stats is not None:
            stats_list.append(mcts.last_parallel_stats)

    mean_probs = np.mean(probs_list, axis=0)
    return {
        'valid_moves': valid_count,
        'times_ms': times,
        'mean_probs': mean_probs,
        'stats_list': stats_list,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--boards', type=str, default='8:4,9:5')
    parser.add_argument('--radii', type=str, default='0,1,2')
    parser.add_argument('--sims', type=int, default=50)
    parser.add_argument('--repeats', type=int, default=5)
    cli = parser.parse_args()

    boards_spec = [tuple(int(x) for x in s.split(':')) for s in cli.boards.split(',') if s.strip()]
    radii = [int(x) for x in cli.radii.split(',') if x.strip()]
    rows = []

    for (n, win_len) in boards_spec:
        nnet_args.arch = 'base'
        nnet_args.num_channels = 64
        base_game = GobangGame(n, win_len, candidate_radius=0)
        torch.manual_seed(42)
        np.random.seed(42)
        nnet = nn(base_game)
        board = make_midgame_board(base_game)

        ref_res = None
        for radius in radii:
            game = GobangGame(n, win_len, candidate_radius=radius)
            res = run_config(game, nnet, board, cli.sims, cli.repeats)

            if radius == 0:
                ref_res = res

            mean_ms = float(np.mean(res['times_ms']))
            std_ms = float(np.std(res['times_ms']))
            if res['stats_list']:
                unique_leaf_ratio = float(np.mean([s['unique_leaf_ratio'] for s in res['stats_list']]))
                dup_edge_ratio = float(np.mean([s['duplicate_edge_ratio'] for s in res['stats_list']]))
            else:
                unique_leaf_ratio = 1.0
                dup_edge_ratio = 0.0

            overlap = distribution_overlap(res['mean_probs'], ref_res['mean_probs']) if ref_res is not None else 1.0
            top1 = int(np.argmax(res['mean_probs']))
            ref_top1 = int(np.argmax(ref_res['mean_probs'])) if ref_res is not None else top1
            top1_agree = 1.0 if top1 == ref_top1 else 0.0

            rows.append({
                'board': f'{n}x{n}',
                'win_len': win_len,
                'candidate_radius': radius,
                'valid_moves': res['valid_moves'],
                'mean_time_ms': round(mean_ms, 3),
                'std_time_ms': round(std_ms, 3),
                'nodes_per_sec': round(cli.sims / (mean_ms / 1000.0), 1) if mean_ms > 0 else 0.0,
                'speedup_vs_r0': round((float(np.mean(ref_res['times_ms'])) / mean_ms), 3) if ref_res is not None and mean_ms > 0 else 1.0,
                'unique_leaf_ratio': round(unique_leaf_ratio, 4),
                'duplicate_edge_ratio': round(dup_edge_ratio, 4),
                'top1_agreement_vs_r0': top1_agree,
                'dist_overlap_vs_r0': round(overlap, 4),
            })
            print(f'{n}x{n} win={win_len} r={radius}: {rows[-1]}')

    os.makedirs('./results', exist_ok=True)
    csv_path = './results/benchmark_candidate_pruning.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open('./results/benchmark_candidate_pruning.json', 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    os.makedirs('./results/curves', exist_ok=True)
    boards_unique = sorted(set(r['board'] for r in rows))
    for bname in boards_unique:
        sub = [r for r in rows if r['board'] == bname]
        labels = [f"r={r['candidate_radius']}" for r in sub]
        times = [r['mean_time_ms'] for r in sub]
        valid = [r['valid_moves'] for r in sub]

        fig, ax1 = plt.subplots()
        ax1.bar(labels, times, color='tab:blue')
        ax1.set_xlabel('Candidate Radius')
        ax1.set_ylabel('Mean Search Time (ms)', color='tab:blue')
        ax1.tick_params(axis='y', labelcolor='tab:blue')

        ax2 = ax1.twinx()
        ax2.plot(labels, valid, marker='o', color='tab:red')
        ax2.set_ylabel('Valid Moves', color='tab:red')
        ax2.tick_params(axis='y', labelcolor='tab:red')
        plt.title(f'Candidate Pruning: {bname} (win={sub[0]["win_len"]})')
        plt.tight_layout()
        plt.savefig(f'./results/curves/candidate_pruning_{bname}.png', dpi=150)
        plt.close()

    print(f'Saved {csv_path}')


if __name__ == '__main__':
    main()
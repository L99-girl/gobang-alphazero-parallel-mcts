import argparse
import csv
import json
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from gobang.GobangGame import GobangGame
from gobang.pytorch.NNet import NNetWrapper as nn
from MCTS import MCTS
from utils import dotdict


def get_benchmark_board(game):
    b = game.getInitBoard()
    # fixed mid-game-ish state (no terminal)
    b[2][2] = 1
    b[2][3] = -1
    b[3][2] = -1
    b[3][3] = 1
    return b


def build_configs():
    return [
        {'name': 'baseline', 'use_parallel': False, 'k': 1, 'use_vl': True},
        {'name': 'parallel_k2', 'use_parallel': True, 'k': 2, 'use_vl': True},
        {'name': 'parallel_k4', 'use_parallel': True, 'k': 4, 'use_vl': True},
        {'name': 'parallel_k8', 'use_parallel': True, 'k': 8, 'use_vl': True},
        {'name': 'parallel_k16', 'use_parallel': True, 'k': 16, 'use_vl': True},
        {'name': 'no_vl_k8', 'use_parallel': True, 'k': 8, 'use_vl': False},
    ]


def distribution_overlap(p, q):
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return float(1.0 - 0.5 * np.sum(np.abs(p - q)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='./results/models/parallel_k8.pth.tar')
    parser.add_argument('--sims', type=int, default=50)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--cpuct', type=float, default=1.0)
    cli = parser.parse_args()

    game = GobangGame(6, 4)
    nnet = nn(game)
    nnet.load_checkpoint(os.path.dirname(cli.checkpoint), os.path.basename(cli.checkpoint))

    board = get_benchmark_board(game)
    configs = build_configs()

    raw_results = {}
    baseline_probs = None
    baseline_top = None
    baseline_mean_ms = None

    for cfg in configs:
        args = dotdict({
            'numMCTSSims': cli.sims,
            'cpuct': cli.cpuct,
            'use_parallel_mcts': cfg['use_parallel'],
            'num_parallel': cfg['k'],
            'use_virtual_loss': cfg['use_vl'],
        })

        times_ms = []
        probs_list = []
        stats_list = []

        for _ in range(cli.repeats):
            mcts = MCTS(game, nnet, args)
            t0 = time.perf_counter()
            probs = mcts.getActionProb(board, temp=1)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)
            probs_list.append(np.asarray(probs, dtype=np.float64))
            if mcts.last_parallel_stats is not None:
                stats_list.append(mcts.last_parallel_stats)

        mean_ms = float(np.mean(times_ms))
        std_ms = float(np.std(times_ms))
        min_ms = float(np.min(times_ms))
        max_ms = float(np.max(times_ms))
        mean_probs = np.mean(probs_list, axis=0)
        top_action = int(np.argmax(mean_probs))

        if cfg['name'] == 'baseline':
            baseline_probs = mean_probs
            baseline_top = top_action
            baseline_mean_ms = mean_ms

        raw_results[cfg['name']] = {
            'config': cfg,
            'times_ms': times_ms,
            'mean_probs': mean_probs,
            'top_action': top_action,
            'stats_list': stats_list,
        }

    rows = []
    for cfg in configs:
        name = cfg['name']
        r = raw_results[name]
        times_ms = r['times_ms']
        mean_ms = float(np.mean(times_ms))
        std_ms = float(np.std(times_ms))
        nodes_per_sec = (cli.sims / (mean_ms / 1000.0)) if mean_ms > 0 else 0.0
        speedup = (baseline_mean_ms / mean_ms) if mean_ms > 0 else 0.0

        if r['stats_list']:
            unique_leaf_ratio = float(np.mean([s['unique_leaf_ratio'] for s in r['stats_list']]))
            dup_edge_ratio = float(np.mean([s['duplicate_edge_ratio'] for s in r['stats_list']]))
        else:
            unique_leaf_ratio = 1.0
            dup_edge_ratio = 0.0

        top1_agreement = 1.0 if r['top_action'] == baseline_top else 0.0
        overlap = distribution_overlap(r['mean_probs'], baseline_probs)

        rows.append({
            'config': name,
            'sims': cli.sims,
            'repeats': cli.repeats,
            'mean_time_ms': round(mean_ms, 3),
            'std_time_ms': round(std_ms, 3),
            'min_time_ms': round(float(np.min(times_ms)), 3),
            'max_time_ms': round(float(np.max(times_ms)), 3),
            'nodes_per_sec': round(nodes_per_sec, 1),
            'speedup_vs_baseline': round(speedup, 3),
            'unique_leaf_ratio': round(unique_leaf_ratio, 4),
            'duplicate_edge_ratio': round(dup_edge_ratio, 4),
            'top1_agreement_vs_baseline': top1_agreement,
            'dist_overlap_vs_baseline': round(overlap, 4),
        })

    os.makedirs('./results', exist_ok=True)
    csv_path = './results/benchmark_mcts.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open('./results/benchmark_mcts.json', 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print(f"Saved {csv_path} and ./results/benchmark_mcts.json")
    for r in rows:
        print(r)

    # Plots
    os.makedirs('./results/curves', exist_ok=True)
    names = [r['config'] for r in rows]
    means = [r['mean_time_ms'] for r in rows]
    stds = [r['std_time_ms'] for r in rows]

    plt.figure()
    plt.bar(names, means, yerr=stds, capsize=4)
    plt.ylabel('Mean Time (ms)')
    plt.title(f'MCTS Search Time (sims={cli.sims}, repeats={cli.repeats})')
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig('./results/curves/benchmark_mcts_time.png', dpi=150)
    plt.close()

    plt.figure()
    xs = [r['mean_time_ms'] for r in rows]
    ys = [r['dist_overlap_vs_baseline'] for r in rows]
    plt.scatter(xs, ys)
    for x, y, r in zip(xs, ys, rows):
        plt.annotate(r['config'], (x, y), fontsize=8)
    plt.xlabel('Mean Time (ms)')
    plt.ylabel('Distribution Overlap vs Baseline')
    plt.title('Time vs Search Quality Tradeoff')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('./results/curves/benchmark_mcts_tradeoff.png', dpi=150)
    plt.close()


if __name__ == '__main__':
    main()
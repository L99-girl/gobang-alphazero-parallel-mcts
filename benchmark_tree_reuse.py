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


def generate_mcts_trajectory(game, nnet, sims, steps=14, seed=123, num_parallel=8):
    """Generate a continuous legal trajectory where board[i+1] follows MCTS-selected action from board[i]."""
    np.random.seed(seed)
    mcts_args = dotdict({
        'numMCTSSims': sims,
        'cpuct': 1.0,
        'use_parallel_mcts': True,
        'num_parallel': num_parallel,
        'use_virtual_loss': True,
    })

    board = game.getInitBoard()
    player = 1
    seq = []

    for _ in range(steps):
        r = game.getGameEnded(board, player)
        if r != 0:
            break

        canonical = game.getCanonicalForm(board, player)
        seq.append(canonical)

        mcts = MCTS(game, nnet, mcts_args)  # fresh search to define reference continuation
        probs = mcts.getActionProb(canonical, temp=1)
        action = int(np.random.choice(len(probs), p=probs))

        board, player = game.getNextState(board, player, action)

    return seq


def distribution_overlap(p, q):
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return float(1.0 - 0.5 * np.sum(np.abs(p - q)))


def run_mode(game, nnet, boards, sims, parallel, num_parallel, reuse, prune):
    mcts_args = dotdict({
        'numMCTSSims': sims,
        'cpuct': 1.0,
        'use_parallel_mcts': parallel,
        'num_parallel': num_parallel,
        'use_virtual_loss': True,
    })

    mcts = MCTS(game, nnet, mcts_args)
    step_times = []
    tree_sizes = []
    probs_list = []
    prune_kept = []

    for i, board in enumerate(boards):
        if not reuse:
            mcts = MCTS(game, nnet, mcts_args)

        t0 = time.perf_counter()
        probs = mcts.getActionProb(board, temp=1)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        step_times.append(dt_ms)
        tree_sizes.append(len(mcts.Ps))
        probs_list.append(np.asarray(probs, dtype=np.float64))

        if reuse and prune and i + 1 < len(boards):
            kept = mcts.prune_to_subtree(boards[i + 1])
            prune_kept.append(kept)

    return {
        'step_times': step_times,
        'tree_sizes': tree_sizes,
        'probs': probs_list,
        'prune_kept': prune_kept,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='./results/models/parallel_k8.pth.tar')
    parser.add_argument('--sims_list', type=str, default='50,200')
    parser.add_argument('--steps', type=int, default=14)
    parser.add_argument('--num_parallel', type=int, default=8)
    cli = parser.parse_args()

    sims_values = [int(x.strip()) for x in cli.sims_list.split(',') if x.strip()]

    game = GobangGame(6, 4)
    nnet = nn(game)
    nnet.load_checkpoint(os.path.dirname(cli.checkpoint), os.path.basename(cli.checkpoint))

    modes = [
        {'name': 'single_no_reuse', 'parallel': False, 'k': 1, 'reuse': False, 'prune': False},
        {'name': 'single_reuse', 'parallel': False, 'k': 1, 'reuse': True, 'prune': False},
        {'name': 'single_reuse_prune', 'parallel': False, 'k': 1, 'reuse': True, 'prune': True},
        {'name': 'k8_no_reuse', 'parallel': True, 'k': cli.num_parallel, 'reuse': False, 'prune': False},
        {'name': 'k8_reuse', 'parallel': True, 'k': cli.num_parallel, 'reuse': True, 'prune': False},
        {'name': 'k8_reuse_prune', 'parallel': True, 'k': cli.num_parallel, 'reuse': True, 'prune': True},
    ]

    rows = []
    curve_data = {}

    for sims in sims_values:
        boards = generate_mcts_trajectory(
            game, nnet, sims=sims, steps=cli.steps, seed=123, num_parallel=cli.num_parallel
        )

        ref_probs = None
        ref_name = 'k8_no_reuse'

        for mode in modes:
            res = run_mode(
                game, nnet, boards, sims=sims,
                parallel=mode['parallel'],
                num_parallel=mode['k'],
                reuse=mode['reuse'],
                prune=mode['prune'],
            )

            if mode['name'] == ref_name:
                ref_probs = res['probs']

            curve_data[(sims, mode['name'])] = res
            prune_mean = float(np.mean(res['prune_kept'])) if res['prune_kept'] else None

            rows.append({
                'sims': sims,
                'mode': mode['name'],
                'steps': len(boards),
                'total_time_ms': round(float(np.sum(res['step_times'])), 2),
                'mean_step_ms': round(float(np.mean(res['step_times'])), 2),
                'max_tree_nodes': int(np.max(res['tree_sizes'])) if res['tree_sizes'] else 0,
                'mean_tree_nodes': round(float(np.mean(res['tree_sizes'])), 1) if res['tree_sizes'] else 0.0,
                'final_tree_nodes': int(res['tree_sizes'][-1]) if res['tree_sizes'] else 0,
                'prune_mean_kept_states': round(prune_mean, 2) if prune_mean is not None else None,
                'top1_agreement': None,
                'dist_overlap': None,
                'speedup_vs_k8_no_reuse': None,
            })

        for row in rows:
            if row['sims'] != sims:
                continue
            mode_name = row['mode']
            probs_list = curve_data[(sims, mode_name)]['probs']
            top1_hits = []
            overlaps = []
            for p, rp in zip(probs_list, ref_probs):
                top1_hits.append(1.0 if int(np.argmax(p)) == int(np.argmax(rp)) else 0.0)
                overlaps.append(distribution_overlap(p, rp))
            row['top1_agreement'] = round(float(np.mean(top1_hits)), 4)
            row['dist_overlap'] = round(float(np.mean(overlaps)), 4)

        ref_row = next(r for r in rows if r['sims'] == sims and r['mode'] == ref_name)
        for row in rows:
            if row['sims'] == sims:
                row['speedup_vs_k8_no_reuse'] = round(
                    ref_row['total_time_ms'] / max(row['total_time_ms'], 1e-9), 3
                )

    os.makedirs('./results', exist_ok=True)
    csv_path = './results/benchmark_tree_reuse.csv'
    fieldnames = [
        'sims', 'mode', 'steps', 'total_time_ms', 'mean_step_ms',
        'max_tree_nodes', 'mean_tree_nodes', 'final_tree_nodes',
        'prune_mean_kept_states', 'top1_agreement', 'dist_overlap', 'speedup_vs_k8_no_reuse'
    ]
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with open('./results/benchmark_tree_reuse.json', 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print(f"Saved {csv_path}")
    for r in rows:
        print(r)

    os.makedirs('./results/curves', exist_ok=True)

    for sims in sims_values:
        plt.figure()
        for mode in modes:
            res = curve_data[(sims, mode['name'])]
            plt.plot(
                list(range(1, len(res['step_times']) + 1)),
                res['tree_sizes'],
                marker='o',
                label=mode['name']
            )
        plt.xlabel('Step in Episode')
        plt.ylabel('Tree Nodes (len(Ps))')
        plt.title(f'Tree Size Growth (sims={sims})')
        plt.legend(fontsize=8)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f'./results/curves/tree_reuse_nodes_sims{sims}.png', dpi=150)
        plt.close()

        plt.figure()
        for mode in modes:
            res = curve_data[(sims, mode['name'])]
            plt.plot(
                list(range(1, len(res['step_times']) + 1)),
                res['step_times'],
                marker='o',
                label=mode['name']
            )
        plt.xlabel('Step in Episode')
        plt.ylabel('Step Search Time (ms)')
        plt.title(f'Per-Step Search Time (sims={sims})')
        plt.legend(fontsize=8)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f'./results/curves/tree_reuse_time_sims{sims}.png', dpi=150)
        plt.close()


if __name__ == '__main__':
    main()
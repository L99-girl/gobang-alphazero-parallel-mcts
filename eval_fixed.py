import argparse
import json
import os
import random
import numpy as np
import torch

from gobang.GobangGame import GobangGame
from gobang.GobangPlayers import RandomPlayer, GreedyGobangPlayer, MinimaxGobangPlayer
from gobang.pytorch.NNet import NNetWrapper as nn
from gobang.pytorch.NNet import args as nnet_args
from MCTS import MCTS
from utils import dotdict


def make_mcts_player(game, nnet, sims=50, parallel=False, num_parallel=8):
    args = dotdict({
        'numMCTSSims': sims,
        'cpuct': 1.0,
        'use_parallel_mcts': parallel,
        'num_parallel': num_parallel,
        'use_virtual_loss': True,
        'reuse_tree': True,
        'prune_tree': False,
        'dirichlet_noise': False,
        'dirichlet_alpha': 0.3,
        'dirichlet_epsilon': 0.25,
    })
    mcts = MCTS(game, nnet, args)
    return lambda x: int(np.argmax(mcts.getActionProb(x, temp=0)))


def play_match(game, mcts_player, opp_player, num_games=20):
    stats = {
        'total': {'games': 0, 'wins': 0, 'losses': 0, 'draws': 0},
        'first': {'games': 0, 'wins': 0, 'losses': 0, 'draws': 0},
        'second': {'games': 0, 'wins': 0, 'losses': 0, 'draws': 0},
    }
    n = game.getBoardSize()[0]

    for g in range(num_games):
        mcts_first = (g % 2 == 0)
        board = game.getInitBoard()
        player = 1
        turn = 0

        while True:
            canonical = game.getCanonicalForm(board, player)
            is_mcts_turn = (turn % 2 == 0 and mcts_first) or (turn % 2 == 1 and not mcts_first)
            action = mcts_player(canonical) if is_mcts_turn else opp_player(canonical)

            mover = player
            board, next_player = game.getNextState(board, player, action)
            r = game.getGameEnded(board, mover)

            if r != 0:
                if abs(r) < 1e-3:
                    outcome = 'draw'
                elif r > 0:
                    outcome = 'win' if is_mcts_turn else 'loss'
                else:
                    outcome = 'loss' if is_mcts_turn else 'win'
                break

            player = next_player
            turn += 1
            if turn >= n * n:
                outcome = 'draw'
                break

        side_key = 'first' if mcts_first else 'second'
        stats['total']['games'] += 1
        stats[side_key]['games'] += 1

        if outcome == 'win':
            stats['total']['wins'] += 1
            stats[side_key]['wins'] += 1
        elif outcome == 'loss':
            stats['total']['losses'] += 1
            stats[side_key]['losses'] += 1
        else:
            stats['total']['draws'] += 1
            stats[side_key]['draws'] += 1

    for k in ['total', 'first', 'second']:
        gnum = stats[k]['games']
        stats[k]['win_rate'] = round(stats[k]['wins'] / gnum, 4) if gnum > 0 else 0.0

    return stats


def aggregate_opponent(per_seed_stats):
    keys = ['total', 'first', 'second']
    agg = {}
    for k in keys:
        agg[k] = {
            'games': sum(s[k]['games'] for s in per_seed_stats),
            'wins': sum(s[k]['wins'] for s in per_seed_stats),
            'losses': sum(s[k]['losses'] for s in per_seed_stats),
            'draws': sum(s[k]['draws'] for s in per_seed_stats),
        }
        agg[k]['win_rate'] = round(agg[k]['wins'] / agg[k]['games'], 4) if agg[k]['games'] > 0 else 0.0

    seed_rates = [s['total']['win_rate'] for s in per_seed_stats]
    agg['per_seed_win_rates'] = seed_rates
    agg['win_rate_mean'] = round(float(np.mean(seed_rates)), 4)
    agg['win_rate_std'] = round(float(np.std(seed_rates)), 4)
    return agg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='./results/models/parallel_k8.pth.tar')
    parser.add_argument('--sims', type=int, default=50)
    parser.add_argument('--games', type=int, default=20)
    parser.add_argument('--seeds', type=str, default='42,43,44')
    parser.add_argument('--parallel', action='store_true')
    parser.add_argument('--num_parallel', type=int, default=8)
    parser.add_argument('--minimax_depth', type=int, default=2)
    parser.add_argument('--arch', type=str, default='base', choices=['base', 'res'])
    parser.add_argument('--res_channels', type=int, default=56)
    parser.add_argument('--res_hidden', type=int, default=288)
    parser.add_argument('--board_size', type=int, default=6)
    parser.add_argument('--win_len', type=int, default=4)
    parser.add_argument('--candidate_radius', type=int, default=0)
    parser.add_argument('--tag', type=str, default='eval')
    cli = parser.parse_args()

    seeds = [int(x.strip()) for x in cli.seeds.split(',') if x.strip()]

    nnet_args.arch = cli.arch
    nnet_args.res_channels = cli.res_channels
    nnet_args.res_hidden = cli.res_hidden

    game = GobangGame(cli.board_size, cli.win_len, cli.candidate_radius)
    nnet = nn(game)
    nnet.load_checkpoint(os.path.dirname(cli.checkpoint), os.path.basename(cli.checkpoint))

    mcts_player = make_mcts_player(
        game, nnet, sims=cli.sims, parallel=cli.parallel, num_parallel=cli.num_parallel
    )

    opponents = {
        'random': RandomPlayer(game).play,
        'greedy': GreedyGobangPlayer(game).play,
        f'minimax_d{cli.minimax_depth}': MinimaxGobangPlayer(game, depth=cli.minimax_depth).play,
    }

    result = {
        'checkpoint': cli.checkpoint,
        'arch': cli.arch,
        'board_size': cli.board_size,
        'win_len': cli.win_len,
        'candidate_radius': cli.candidate_radius,
        'sims': cli.sims,
        'games_per_seed': cli.games,
        'seeds': seeds,
        'swap_sides': True,
        'opponents': {},
    }

    for opp_name, opp_play in opponents.items():
        per_seed = []
        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            st = play_match(game, mcts_player, opp_play, num_games=cli.games)
            per_seed.append(st)

        agg = aggregate_opponent(per_seed)
        agg['per_seed'] = per_seed
        result['opponents'][opp_name] = agg

        print(
            f"[{opp_name}] total {agg['total']['wins']}/{agg['total']['games']} "
            f"win_rate={agg['total']['win_rate']:.3f} "
            f"(first={agg['first']['win_rate']:.3f}, second={agg['second']['win_rate']:.3f}, "
            f"mean±std={agg['win_rate_mean']:.3f}±{agg['win_rate_std']:.3f})"
        )

    os.makedirs('./results', exist_ok=True)
    out_path = f'./results/eval_fixed_{cli.tag}_swapped.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_path}")


if __name__ == '__main__':
    main()
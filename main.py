import argparse
import logging
import random

import coloredlogs
import numpy as np
import torch

from Coach import Coach
from gobang.GobangGame import GobangGame as Game
from gobang.pytorch.NNet import NNetWrapper as nn
from gobang.pytorch.NNet import args as nnet_args
from utils import *

log = logging.getLogger(__name__)

coloredlogs.install(level='INFO')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--iters', type=int, default=5)
    parser.add_argument('--eps', type=int, default=10)
    parser.add_argument('--sims', type=int, default=25)
    parser.add_argument('--arena', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--parallel', action='store_true')
    parser.add_argument('--num_parallel', type=int, default=8)
    parser.add_argument('--no_reuse', action='store_true')
    parser.add_argument('--prune_tree', action='store_true')
    parser.add_argument('--dirichlet_noise', action='store_true')
    parser.add_argument('--dirichlet_alpha', type=float, default=0.3)
    parser.add_argument('--dirichlet_eps', type=float, default=0.25)
    parser.add_argument('--opponent_pool', action='store_true')
    parser.add_argument('--max_pool_size', type=int, default=5)
    parser.add_argument('--pool_sample_prob', type=float, default=0.5)
    parser.add_argument('--prioritized_replay', action='store_true')
    parser.add_argument('--replay_boost_latest', type=int, default=2)
    parser.add_argument('--replay_recent_window', type=int, default=2)
    parser.add_argument('--arch', type=str, default='base', choices=['base', 'res'])
    parser.add_argument('--res_channels', type=int, default=56)
    parser.add_argument('--res_hidden', type=int, default=288)
    parser.add_argument('--board_size', type=int, default=6)
    parser.add_argument('--win_len', type=int, default=4)
    parser.add_argument('--candidate_radius', type=int, default=0)
    parser.add_argument('--tag', type=str, default='baseline')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--channels', type=int, default=64)
    cli_args = parser.parse_args()

    random.seed(cli_args.seed)
    np.random.seed(cli_args.seed)
    torch.manual_seed(cli_args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cli_args.seed)

    nnet_args.epochs = cli_args.epochs
    nnet_args.num_channels = cli_args.channels
    nnet_args.tag = cli_args.tag
    nnet_args.arch = cli_args.arch
    nnet_args.res_channels = cli_args.res_channels
    nnet_args.res_hidden = cli_args.res_hidden

    args = dotdict({
        'numIters': cli_args.iters,
        'numEps': cli_args.eps,
        'tempThreshold': 10,
        'updateThreshold': 0.55,
        'maxlenOfQueue': 100000,
        'numMCTSSims': cli_args.sims,
        'arenaCompare': cli_args.arena,
        'cpuct': 1.0,
        'checkpoint': './temp/',
        'load_model': False,
        'load_folder_file': ('./temp', 'best.pth.tar'),
        'numItersForTrainExamplesHistory': 20,
        'use_parallel_mcts': cli_args.parallel,
        'num_parallel': cli_args.num_parallel,
        'use_virtual_loss': True,
        'reuse_tree': not cli_args.no_reuse,
        'prune_tree': cli_args.prune_tree,
        'dirichlet_noise': cli_args.dirichlet_noise,
        'dirichlet_alpha': cli_args.dirichlet_alpha,
        'dirichlet_epsilon': cli_args.dirichlet_eps,
        'use_opponent_pool': cli_args.opponent_pool,
        'max_pool_size': cli_args.max_pool_size,
        'pool_sample_prob': cli_args.pool_sample_prob,
        'use_prioritized_replay': cli_args.prioritized_replay,
        'replay_boost_latest': cli_args.replay_boost_latest,
        'replay_recent_window': cli_args.replay_recent_window,
        'arch': cli_args.arch,
        'board_size': cli_args.board_size,
        'win_len': cli_args.win_len,
        'candidate_radius': cli_args.candidate_radius,
        'tag': cli_args.tag,
    })

    log.info('Loading %s...', Game.__name__)
    g = Game(cli_args.board_size, cli_args.win_len, cli_args.candidate_radius)

    log.info('Loading %s...', nn.__name__)
    nnet = nn(g)

    if args.load_model:
        log.info('Loading checkpoint "%s/%s"...', args.load_folder_file[0], args.load_folder_file[1])
        nnet.load_checkpoint(args.load_folder_file[0], args.load_folder_file[1])
    else:
        log.warning('Not loading a checkpoint!')

    log.info('Loading the Coach...')
    c = Coach(g, nnet, args)

    if args.load_model:
        log.info("Loading 'trainExamples' from file...")
        c.loadTrainExamples()

    log.info('Starting the learning process 🎉')
    c.learn()


if __name__ == "__main__":
    main()
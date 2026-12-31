import argparse
import json
import os
import numpy as np

from gobang.GobangGame import GobangGame
from gobang.GobangPlayers import RandomPlayer, GreedyGobangPlayer
from gobang.pytorch.NNet import NNetWrapper as nn
from MCTS import MCTS
from utils import dotdict


def make_mcts_player(game, nnet, sims=50, parallel=False, num_parallel=8):
    args = dotdict({
        'numMCTSSims': sims,
        'cpuct': 1.0,
        'use_parallel_mcts': parallel,
        'num_parallel': num_parallel,
    })
    mcts = MCTS(game, nnet, args)
    return lambda x: int(np.argmax(mcts.getActionProb(x, temp=0)))


def play_match(game, p1, p2, num_games=50):
    p1wins = p2wins = draws = 0
    n = game.getBoardSize()[0]
    for _ in range(num_games):
        board = game.getInitBoard()
        player = 1
        turn = 0
        while True:
            canonical = game.getCanonicalForm(board, player)
            if turn % 2 == 0:
                action = p1(canonical)
            else:
                action = p2(canonical)

            mover = player
            board, next_player = game.getNextState(board, player, action)
            r = game.getGameEnded(board, mover)

            if r != 0:
                if abs(r) < 1e-3:
                    draws += 1
                elif r > 0:
                    if turn % 2 == 0:
                        p1wins += 1
                    else:
                        p2wins += 1
                else:
                    if turn % 2 == 0:
                        p2wins += 1
                    else:
                        p1wins += 1
                break

            player = next_player
            turn += 1
            if turn >= n * n:
                draws += 1
                break
    return p1wins, p2wins, draws


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='./temp/best.pth.tar')
    parser.add_argument('--sims', type=int, default=50)
    parser.add_argument('--games', type=int, default=50)
    parser.add_argument('--parallel', action='store_true')
    parser.add_argument('--num_parallel', type=int, default=8)
    parser.add_argument('--tag', type=str, default='eval')
    cli = parser.parse_args()

    game = GobangGame(6, 4)
    nnet = nn(game)
    nnet.load_checkpoint(os.path.dirname(cli.checkpoint), os.path.basename(cli.checkpoint))

    mcts_player = make_mcts_player(
        game, nnet, sims=cli.sims, parallel=cli.parallel, num_parallel=cli.num_parallel
    )
    random_player = RandomPlayer(game).play
    greedy_player = GreedyGobangPlayer(game).play

    res = {}
    for name, opp in [('random', random_player), ('greedy', greedy_player)]:
        w, l, d = play_match(game, mcts_player, opp, num_games=cli.games)
        res[name] = {
            'wins': w,
            'losses': l,
            'draws': d,
            'win_rate': round(w / cli.games, 4)
        }
        print(f"vs {name}: wins={w}, losses={l}, draws={d}, win_rate={w / cli.games:.3f}")

    os.makedirs('./results', exist_ok=True)
    with open(f'./results/eval_fixed_{cli.tag}.json', 'w') as f:
        json.dump(res, f, indent=2)


if __name__ == '__main__':
    main()
import csv
import logging
import os
import sys
import time
from collections import deque
from pickle import Pickler, Unpickler
from random import shuffle, choice, random

import numpy as np
from tqdm import tqdm

from Arena import Arena
from MCTS import MCTS

log = logging.getLogger(__name__)


class Coach():
    def __init__(self, game, nnet, args):
        self.game = game
        self.nnet = nnet
        self.pnet = self.nnet.__class__(self.game)
        self.args = args
        self.mcts = MCTS(self.game, self.nnet, self.args)
        self.trainExamplesHistory = []
        self.skipFirstSelfPlay = False
        self.opponent_pool = []

    def executeEpisode(self):
        trainExamples = []
        board = self.game.getInitBoard()
        self.curPlayer = 1
        episodeStep = 0

        while True:
            episodeStep += 1
            canonicalBoard = self.game.getCanonicalForm(board, self.curPlayer)
            temp = int(episodeStep < self.args.tempThreshold)

            if not self.args.get('reuse_tree', True):
                self.mcts = MCTS(self.game, self.nnet, self.args)

            pi = self.mcts.getActionProb(canonicalBoard, temp=temp)
            sym = self.game.getSymmetries(canonicalBoard, pi)
            for b, p in sym:
                trainExamples.append([b, self.curPlayer, p, None])

            action = np.random.choice(len(pi), p=pi)
            board, self.curPlayer = self.game.getNextState(board, self.curPlayer, action)

            r = self.game.getGameEnded(board, self.curPlayer)

            if r != 0:
                return [(x[0], x[2], r * ((-1) ** (x[1] != self.curPlayer))) for x in trainExamples]

            if self.args.get('reuse_tree', True) and self.args.get('prune_tree', False):
                next_canonical = self.game.getCanonicalForm(board, self.curPlayer)
                self.mcts.prune_to_subtree(next_canonical)

    def learn(self):
        for i in range(1, self.args.numIters + 1):
            log.info(f'Starting Iter #{i} ...')
            iter_start = time.time()

            if not self.skipFirstSelfPlay or i > 1:
                iterationTrainExamples = deque([], maxlen=self.args.maxlenOfQueue)

                for _ in tqdm(range(self.args.numEps), desc="Self Play"):
                    self.mcts = MCTS(self.game, self.nnet, self.args)
                    iterationTrainExamples += self.executeEpisode()

                self.trainExamplesHistory.append(iterationTrainExamples)

            if len(self.trainExamplesHistory) > self.args.numItersForTrainExamplesHistory:
                log.warning(
                    f"Removing the oldest entry in trainExamples. len(trainExamplesHistory) = {len(self.trainExamplesHistory)}")
                self.trainExamplesHistory.pop(0)

            self.saveTrainExamples(i - 1)

            trainExamples = []
            hist_len = len(self.trainExamplesHistory)
            if self.args.get('use_prioritized_replay', False):
                boost_latest = int(self.args.get('replay_boost_latest', 2))
                recent_window = int(self.args.get('replay_recent_window', 2))
                for idx, e in enumerate(self.trainExamplesHistory):
                    repeat = boost_latest if idx >= hist_len - recent_window else 1
                    for _ in range(repeat):
                        trainExamples.extend(e)
            else:
                for e in self.trainExamplesHistory:
                    trainExamples.extend(e)
            shuffle(trainExamples)

            entropies = []
            for ex in trainExamples:
                p = np.asarray(ex[1], dtype=np.float64)
                p = p[p > 0]
                if len(p) > 0:
                    entropies.append(float(-np.sum(p * np.log(p))))
            avg_target_entropy = round(float(np.mean(entropies)), 4) if entropies else 0.0

            self.nnet.save_checkpoint(folder=self.args.checkpoint, filename='temp.pth.tar')
            self.pnet.load_checkpoint(folder=self.args.checkpoint, filename='temp.pth.tar')

            opponent_source = 'prev'
            if self.args.get('use_opponent_pool', False) and self.opponent_pool:
                if random() < float(self.args.get('pool_sample_prob', 0.5)):
                    chosen = choice(self.opponent_pool)
                    self.pnet.load_checkpoint(folder=self.args.checkpoint, filename=chosen)
                    opponent_source = chosen
                else:
                    opponent_source = 'prev'

            pmcts = MCTS(self.game, self.pnet, self.args)

            # 保证训练时 NNetWrapper 使用当前 tag 写 losses_{tag}.csv
            if hasattr(self.nnet, 'tag'):
                self.nnet.tag = self.args.get('tag', 'default')

            self.nnet.train(trainExamples)
            nmcts = MCTS(self.game, self.nnet, self.args)

            log.info('PITTING AGAINST PREVIOUS VERSION')
            arena = Arena(lambda x: np.argmax(pmcts.getActionProb(x, temp=0)),
                          lambda x: np.argmax(nmcts.getActionProb(x, temp=0)), self.game)
            pwins, nwins, draws = arena.playGames(self.args.arenaCompare)

            log.info('NEW/PREV WINS : %d / %d ; DRAWS : %d' % (nwins, pwins, draws))

            accepted = 1 if (pwins + nwins > 0 and float(nwins) / (pwins + nwins) >= self.args.updateThreshold) else 0
            elapsed = time.time() - iter_start
            os.makedirs('./results', exist_ok=True)
            tag = self.args.get('tag', 'default')
            csv_path = os.path.join('./results', f'metrics_{tag}.csv')
            file_exists = os.path.isfile(csv_path)
            with open(csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow([
                        'iter', 'pwins', 'nwins', 'draws', 'accepted',
                        'iter_time_sec', 'avg_target_entropy',
                        'opponent_source', 'pool_size'
                    ])
                writer.writerow([
                    i, pwins, nwins, draws, accepted,
                    round(elapsed, 2), avg_target_entropy,
                    opponent_source, len(self.opponent_pool)
                ])

            if pwins + nwins == 0 or float(nwins) / (pwins + nwins) < self.args.updateThreshold:
                log.info('REJECTING NEW MODEL')
                self.nnet.load_checkpoint(folder=self.args.checkpoint, filename='temp.pth.tar')
            else:
                log.info('ACCEPTING NEW MODEL')
                self.nnet.save_checkpoint(folder=self.args.checkpoint, filename=self.getCheckpointFile(i))
                self.nnet.save_checkpoint(folder=self.args.checkpoint, filename='best.pth.tar')
                if self.args.get('use_opponent_pool', False):
                    self.opponent_pool.append(self.getCheckpointFile(i))
                    max_pool = int(self.args.get('max_pool_size', 5))
                    if len(self.opponent_pool) > max_pool:
                        self.opponent_pool.pop(0)

    def getCheckpointFile(self, iteration):
        return 'checkpoint_' + str(iteration) + '.pth.tar'

    def saveTrainExamples(self, iteration):
        folder = self.args.checkpoint
        if not os.path.exists(folder):
            os.makedirs(folder)
        filename = os.path.join(folder, self.getCheckpointFile(iteration) + ".examples")
        with open(filename, "wb+") as f:
            Pickler(f).dump(self.trainExamplesHistory)

    def loadTrainExamples(self):
        modelFile = os.path.join(self.args.load_folder_file[0], self.args.load_folder_file[1])
        examplesFile = modelFile + ".examples"
        if not os.path.isfile(examplesFile):
            log.warning(f'File "{examplesFile}" with trainExamples not found!')
            r = input("Continue? [y|n]")
            if r != "y":
                sys.exit()
        else:
            log.info("File with trainExamples found. Loading it...")
            with open(examplesFile, "rb") as f:
                self.trainExamplesHistory = Unpickler(f).load()
            log.info('Loading done!')
            self.skipFirstSelfPlay = True
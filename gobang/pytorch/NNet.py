import csv
import os
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from NeuralNet import NeuralNet
from .GobangNNet import GobangNNet as GobangNNetPyTorch, args
from .GobangResNNet import GobangResNNet


class NNetWrapper(NeuralNet):
    def __init__(self, game):
        arch = getattr(args, 'arch', 'base')
        if arch == 'res':
            self.nnet = GobangResNNet(game, args)
        else:
            self.nnet = GobangNNetPyTorch(game)

        self.board_x, self.board_y = game.getBoardSize()
        self.action_size = game.getActionSize()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.nnet.to(self.device)
        self.tag = getattr(args, 'tag', 'default')

    def train(self, examples):
        input_boards, target_pis, target_vs = list(zip(*examples))
        input_boards = np.asarray(input_boards)
        target_pis = np.asarray(target_pis)
        target_vs = np.asarray(target_vs)

        dataset = TensorDataset(
            torch.FloatTensor(input_boards),
            torch.FloatTensor(target_pis),
            torch.FloatTensor(target_vs).view(-1, 1)
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

        optimizer = optim.Adam(self.nnet.parameters(), lr=args.lr)
        self.nnet.train()

        total_loss_pi = 0.0
        total_loss_v = 0.0
        total_entropy = 0.0
        batches = 0

        for _ in range(args.epochs):
            for boards, pis, vs in loader:
                boards, pis, vs = boards.to(self.device), pis.to(self.device), vs.to(self.device)
                optimizer.zero_grad()
                out_pi, out_v = self.nnet(boards)
                loss_pi = -torch.sum(pis * out_pi) / pis.size(0)
                loss_v = torch.sum((vs - out_v) ** 2) / vs.size(0)
                loss = loss_pi + loss_v
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    out_probs = torch.exp(out_pi)
                    batch_entropy = -torch.sum(out_probs * out_pi, dim=1).mean()

                total_loss_pi += float(loss_pi.item())
                total_loss_v += float(loss_v.item())
                total_entropy += float(batch_entropy.item())
                batches += 1

        avg_pi = total_loss_pi / max(batches, 1)
        avg_v = total_loss_v / max(batches, 1)
        avg_entropy = total_entropy / max(batches, 1)

        tag = getattr(self, 'tag', None) or getattr(args, 'tag', 'default')
        os.makedirs('./results', exist_ok=True)
        loss_csv = os.path.join('./results', f'losses_{tag}.csv')
        file_exists = os.path.isfile(loss_csv)
        with open(loss_csv, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['num_examples', 'loss_pi', 'loss_v', 'loss_total', 'policy_entropy'])
            writer.writerow([
                len(examples),
                round(avg_pi, 6),
                round(avg_v, 6),
                round(avg_pi + avg_v, 6),
                round(avg_entropy, 6),
            ])

    def predict(self, board):
        board = torch.FloatTensor(board).to(self.device)
        board = board.unsqueeze(0)
        self.nnet.eval()
        with torch.no_grad():
            pi, v = self.nnet(board)
        return torch.exp(pi).cpu().numpy()[0], float(v.cpu().numpy().reshape(-1)[0])

    def predict_batch(self, boards):
        boards = np.asarray(boards)
        tensor = torch.FloatTensor(boards).to(self.device)
        self.nnet.eval()
        with torch.no_grad():
            pis, vs = self.nnet(tensor)
        pis = torch.exp(pis).cpu().numpy()
        vs = vs.cpu().numpy().reshape(-1)
        return pis, vs

    def save_checkpoint(self, folder='checkpoint', filename='checkpoint.pth.tar'):
        filepath = os.path.join(folder, filename)
        if not os.path.exists(folder):
            os.makedirs(folder, exist_ok=True)
        torch.save(self.nnet.state_dict(), filepath)

    def load_checkpoint(self, folder='checkpoint', filename='checkpoint.pth.tar'):
        filepath = os.path.join(folder, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"No model in path {filepath}")
        map_location = None if torch.cuda.is_available() else 'cpu'
        self.nnet.load_state_dict(torch.load(filepath, map_location=map_location, weights_only=True))
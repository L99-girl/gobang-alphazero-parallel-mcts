import torch
import torch.nn as nn
import torch.nn.functional as F

from .GobangNNet import args as shared_args


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 1)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * y


class ResBlock(nn.Module):
    """Conv-BN-ReLU-Conv-BN-SE + skip + ReLU."""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return F.relu(out + x)


class GobangResNNet(nn.Module):
    def __init__(self, game, args=None):
        super().__init__()
        self.args = args if args is not None else shared_args
        self.board_x, self.board_y = game.getBoardSize()
        self.action_size = game.getActionSize()

        channels = self.args.get('res_channels', 56)
        hidden = self.args.get('res_hidden', 288)
        self.channels = channels

        self.stem_conv = nn.Conv2d(1, channels, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)

        self.res1 = ResBlock(channels)
        self.res2 = ResBlock(channels)

        flat_dim = channels * self.board_x * self.board_y
        self.fc1 = nn.Linear(flat_dim, hidden)
        self.fc_bn1 = nn.BatchNorm1d(hidden)

        self.fc2 = nn.Linear(hidden, 128)
        self.fc_bn2 = nn.BatchNorm1d(128)

        self.fc3 = nn.Linear(128, self.action_size)
        self.fc4 = nn.Linear(128, 1)

    def forward(self, s):
        # s: batch_size x board_x x board_y
        s = s.view(-1, 1, self.board_x, self.board_y)
        s = F.relu(self.stem_bn(self.stem_conv(s)))
        s = self.res1(s)
        s = self.res2(s)
        s = s.reshape(-1, self.channels * self.board_x * self.board_y)

        dropout = self.args.get('dropout', 0.3)
        s = F.dropout(F.relu(self.fc_bn1(self.fc1(s))), p=dropout, training=self.training)
        s = F.dropout(F.relu(self.fc_bn2(self.fc2(s))), p=dropout, training=self.training)

        pi = self.fc3(s)
        v = self.fc4(s)
        return F.log_softmax(pi, dim=1), torch.tanh(v)
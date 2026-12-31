import json
import os

from gobang.GobangGame import GobangGame
from gobang.pytorch.GobangNNet import GobangNNet
from gobang.pytorch.GobangResNNet import GobangResNNet
from gobang.pytorch.NNet import args as nnet_args
from utils import dotdict


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def main():
    game = GobangGame(6, 4)

    base_args = dotdict({
        'num_channels': 64,
        'dropout': 0.3,
    })
    res_args = dotdict({
        'res_channels': 56,
        'res_hidden': 288,
        'dropout': 0.3,
    })

    base_model = GobangNNet(game)
    res_model = GobangResNNet(game, res_args)

    base_n = count_params(base_model)
    res_n = count_params(res_model)
    diff_pct = (res_n - base_n) / base_n * 100.0

    result = {
        'baseline_params': base_n,
        'resnet_se_params': res_n,
        'diff': res_n - base_n,
        'diff_pct': round(diff_pct, 2),
        'res_channels': 56,
        'res_hidden': 288,
        'aligned_within_10pct': abs(diff_pct) <= 10.0,
    }

    os.makedirs('./results', exist_ok=True)
    with open('./results/param_alignment.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    with open('./results/param_alignment.md', 'w', encoding='utf-8') as f:
        f.write('| Model | Channels / Hidden | Params | Diff vs Baseline |\n')
        f.write('|---|---:|---:|---:|\n')
        f.write(f'| GobangNNet (baseline) | 64 | {base_n} | 0 |\n')
        f.write(f'| GobangResNNet (Res+SE) | 56 / 288 | {res_n} | {diff_pct:+.2f}% |\n')

    print(result)


if __name__ == '__main__':
    main()
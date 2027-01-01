import argparse
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import numpy as np

from MCTS import MCTS
from gobang.GobangGame import GobangGame
from gobang.pytorch.NNet import NNetWrapper as nn
from gobang.pytorch.NNet import args as nnet_args
from utils import dotdict

_MODEL_CACHE = {}


def infer_model_meta(name):
    lower = name.lower()
    arch = 'res' if 'res' in lower else 'base'
    if 'board8' in lower:
        board_size, win_len, candidate_radius = 8, 4, 1
    elif 'board9' in lower:
        board_size, win_len, candidate_radius = 9, 5, 2
    else:
        board_size, win_len, candidate_radius = 6, 4, 0
    return {
        'arch': arch,
        'board_size': board_size,
        'win_len': win_len,
        'candidate_radius': candidate_radius,
    }


def list_available_models():
    models = {
        'random_init_6x6': {
            'arch': 'base',
            'board_size': 6,
            'win_len': 4,
            'candidate_radius': 0,
            'path': None,
            'random_init': True,
        }
    }
    model_dir = './results/models'
    if os.path.isdir(model_dir):
        for path in sorted(glob.glob(os.path.join(model_dir, '*.pth.tar'))):
            fname = os.path.basename(path)
            base = fname[:-len('.pth.tar')] if fname.endswith('.pth.tar') else os.path.splitext(fname)[0]
            if base not in models:
                meta = infer_model_meta(base)
                meta['path'] = path
                meta['random_init'] = False
                models[base] = meta
    return {k: models[k] for k in sorted(models.keys())}


def get_or_load_model(model_name):
    models = list_available_models()
    if model_name not in models:
        if 'random_init_6x6' in models:
            model_name = 'random_init_6x6'
        else:
            model_name = list(models.keys())[0]
    meta = models[model_name]
    cache_key = (
        model_name,
        meta.get('path'),
        meta['arch'],
        meta['board_size'],
        meta['win_len'],
        meta['candidate_radius'],
    )
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    nnet_args.arch = meta['arch']
    nnet_args.num_channels = 64
    nnet_args.res_channels = 56
    nnet_args.res_hidden = 288
    nnet_args.dropout = 0.3

    game = GobangGame(meta['board_size'], meta['win_len'], meta['candidate_radius'])
    nnet = nn(game)

    warning = ''
    path = meta.get('path')
    if path and os.path.isfile(path):
        try:
            nnet.load_checkpoint(os.path.dirname(path), os.path.basename(path))
        except Exception as e:
            warning = f'模型加载失败，回退随机初始化: {e}'
    else:
        warning = '未找到 .pth.tar 权重（.gitignore 已忽略），当前使用随机初始化演示。'

    result = (game, nnet, meta, warning)
    _MODEL_CACHE[cache_key] = result
    return result


def parse_move_string(move_str, n):
    if move_str is None:
        return None
    s = str(move_str).strip().lower()
    if s == 'pass':
        return n * n
    try:
        if ',' in s:
            x_str, y_str = s.split(',', 1)
        else:
            parts = s.split()
            if len(parts) < 2:
                return None
            x_str, y_str = parts[0], parts[1]
        x = int(x_str.strip())
        y = int(y_str.strip())
        if 0 <= x < n and 0 <= y < n:
            return n * x + y
    except Exception:
        return None
    return None


def run_mcts_analysis(game, nnet, board, player, sims=50, parallel=True, num_parallel=8):
    if game.getGameEnded(board, player) != 0:
        return None

    n = game.getBoardSize()[0]
    n_cells = n * n
    canonical = game.getCanonicalForm(board, player)

    mcts_args = dotdict({
        'numMCTSSims': int(sims),
        'cpuct': 1.0,
        'use_parallel_mcts': bool(parallel and int(num_parallel) > 1),
        'num_parallel': int(num_parallel),
        'use_virtual_loss': True,
        'reuse_tree': True,
        'prune_tree': False,
        'dirichlet_noise': False,
        'dirichlet_alpha': 0.3,
        'dirichlet_epsilon': 0.25,
    })

    mcts = MCTS(game, nnet, mcts_args)
    probs = mcts.getActionProb(canonical, temp=1)
    root_s = game.stringRepresentation(canonical)

    visits = np.zeros(n_cells, dtype=np.float64)
    priors = np.zeros(n_cells, dtype=np.float64)
    qvals = np.full(n_cells, np.nan, dtype=np.float64)

    root_ps = mcts.clean_Ps.get(root_s)
    if root_ps is None:
        root_ps = mcts.Ps.get(root_s, np.zeros(game.getActionSize()))

    for a in range(n_cells):
        visits[a] = float(mcts.Nsa.get((root_s, a), 0))
        if a < len(root_ps):
            priors[a] = float(root_ps[a])
        if (root_s, a) in mcts.Qsa:
            qvals[a] = float(mcts.Qsa[(root_s, a)])

    pass_visits = int(mcts.Nsa.get((root_s, n_cells), 0))
    pass_prob = float(probs[n_cells]) if len(probs) > n_cells else 0.0

    if np.sum(visits) > 0:
        top_action = int(np.argmax(visits))
    else:
        top_action = int(np.argmax(probs))

    if top_action >= n_cells:
        top_xy = (-1, -1)
    else:
        top_xy = divmod(top_action, n)

    pi_nn, v_nn = nnet.predict(canonical)

    return {
        'n': n,
        'visits': visits.reshape(n, n),
        'priors': priors.reshape(n, n),
        'qvals': qvals.reshape(n, n),
        'pass_visits': pass_visits,
        'pass_prob': pass_prob,
        'top_action': top_action,
        'top_xy': top_xy,
        'root_value': float(v_nn),
        'policy_entropy': float(mcts.last_policy_entropy) if mcts.last_policy_entropy is not None else 0.0,
        'probs': np.asarray(probs, dtype=np.float64),
    }


def render_board_and_heatmap(game, board, last_move, analysis):
    plt.close('all')
    n = game.getBoardSize()[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.4))

    # Board
    cmap = ListedColormap(['#ffffff', '#f1f3f5', '#222222'])
    ax1.imshow(board, origin='lower', cmap=cmap, vmin=-1, vmax=1)
    for x in range(n):
        for y in range(n):
            val = board[x][y]
            if val == 1:
                text, color = 'X', 'white'
            elif val == -1:
                text, color = 'O', 'black'
            else:
                text, color = '', 'gray'
            ax1.text(y, x, text, ha='center', va='center', color=color, fontsize=12, fontweight='bold')
    ax1.set_xticks(range(n))
    ax1.set_yticks(range(n))
    ax1.set_xlabel('y (col)')
    ax1.set_ylabel('x (row)')
    ax1.set_title('Board')
    ax1.grid(True, color='#adb5bd', linewidth=0.5)

    if last_move is not None:
        lx, ly = last_move
        if 0 <= lx < n and 0 <= ly < n:
            rect = Rectangle((ly - 0.5, lx - 0.5), 1, 1, fill=False, edgecolor='dodgerblue', linewidth=2.5)
            ax1.add_patch(rect)

    # Heatmap
    if analysis is None:
        ax2.text(0.5, 0.5, 'Game Over / No Analysis', ha='center', va='center', transform=ax2.transAxes)
        ax2.set_axis_off()
        fig.tight_layout()
        return fig

    visits = analysis['visits']
    priors = analysis['priors']
    data = visits if np.sum(visits) > 0 else priors

    im = ax2.imshow(data, origin='lower', cmap='YlOrRd')
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    for x in range(n):
        for y in range(n):
            v = visits[x, y]
            p = priors[x, y]
            if v > 0:
                label = f'{int(v)}'
            elif p > 0.005:
                label = f'{p:.2f}'
            else:
                label = ''
            ax2.text(y, x, label, ha='center', va='center', fontsize=9)

    tx, ty = analysis['top_xy']
    if tx >= 0 and ty >= 0:
        rect = Rectangle((ty - 0.5, tx - 0.5), 1, 1, fill=False, edgecolor='dodgerblue', linewidth=2.5)
        ax2.add_patch(rect)

    ax2.set_xticks(range(n))
    ax2.set_yticks(range(n))
    ax2.set_xlabel('y (col)')
    ax2.set_ylabel('x (row)')
    ax2.set_title(
        f"MCTS Visits (top=({tx},{ty}), v={analysis['root_value']:.3f}, H={analysis['policy_entropy']:.2f})"
    )

    fig.tight_layout()
    return fig


def save_example_heatmap(out_dir='./results/curves'):
    os.makedirs(out_dir, exist_ok=True)
    models = list_available_models()
    if 'dir_k8' in models:
        model_name = 'dir_k8'
    elif 'parallel_k8' in models:
        model_name = 'parallel_k8'
    else:
        model_name = 'random_init_6x6'

    game, nnet, meta, warning = get_or_load_model(model_name)
    board = game.getInitBoard()
    n = game.getBoardSize()[0]
    if n >= 6:
        mid = n // 2
        board[mid - 1][mid - 1] = 1
        board[mid][mid] = -1
        board[mid - 1][mid] = -1
        board[mid][mid - 1] = 1
    else:
        board[0][0] = 1
        board[0][1] = -1

    player = 1
    analysis = run_mcts_analysis(game, nnet, board, player, sims=50, parallel=True, num_parallel=8)
    fig = render_board_and_heatmap(game, board, None, analysis)
    out_path = os.path.join(out_dir, 'demo_mcts_heatmap.png')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return out_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--example', action='store_true')
    parser.add_argument('--out_dir', type=str, default='./results/curves')
    cli = parser.parse_args()
    if cli.example:
        path = save_example_heatmap(cli.out_dir)
        print(f'Saved example heatmap to {path}')
    else:
        for name, meta in list_available_models().items():
            print(name, meta)
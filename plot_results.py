import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

CORE_TAGS = ['baseline', 'parallel_k4', 'parallel_k8']
NOISE_TAGS = ['ctrl_k8', 'dir_k8']
STABILITY_TAGS = ['dir_pool_k8', 'dir_replay_k8', 'dir_pool_replay_k8']
ALL_TAGS = CORE_TAGS + NOISE_TAGS + STABILITY_TAGS
ENTROPY_TAGS = NOISE_TAGS + STABILITY_TAGS
MAX_ITERS = 20


def read_rows(path, max_rows=None):
    if not os.path.isfile(path):
        return []
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if max_rows is not None:
        rows = rows[:max_rows]
    return rows


def safe_float(val, default=0.0):
    if val is None or val == '' or val == 'None':
        return default
    try:
        return float(val)
    except Exception:
        return default


def summarize(tag):
    m = read_rows(f'./results/metrics_{tag}.csv', MAX_ITERS)
    l = read_rows(f'./results/losses_{tag}.csv', MAX_ITERS)
    if not m:
        return None

    times = [safe_float(r.get('iter_time_sec')) for r in m]
    acc = [int(safe_float(r.get('accepted'))) for r in m]
    pw = sum(int(safe_float(r.get('pwins'))) for r in m)
    nw = sum(int(safe_float(r.get('nwins'))) for r in m)
    dr = sum(int(safe_float(r.get('draws'))) for r in m)

    ent_col = []
    if m and 'avg_target_entropy' in m[0]:
        for r in m:
            v = r.get('avg_target_entropy')
            if v not in (None, '', 'None'):
                ent_col.append(safe_float(v))

    pool_sizes = []
    pool_hits = 0
    if m and 'pool_size' in m[0]:
        for r in m:
            pool_sizes.append(int(safe_float(r.get('pool_size'))))
    if m and 'opponent_source' in m[0]:
        pool_hits = sum(1 for r in m if r.get('opponent_source', 'prev') != 'prev')

    final_loss_total = None
    final_policy_entropy = None
    if l:
        final_loss_total = safe_float(l[-1].get('loss_total'))
        if 'policy_entropy' in l[-1]:
            final_policy_entropy = safe_float(l[-1].get('policy_entropy'))

    return {
        'tag': tag,
        'iters': len(m),
        'total_time_sec': round(sum(times), 2),
        'avg_iter_time_sec': round(sum(times) / max(len(times), 1), 2),
        'accepted_count': sum(acc),
        'total_pwins': pw,
        'total_nwins': nw,
        'total_draws': dr,
        'new_win_rate': round(nw / (pw + nw), 4) if (pw + nw) > 0 else 0.0,
        'last_target_entropy': round(ent_col[-1], 4) if ent_col else None,
        'final_pool_size': pool_sizes[-1] if pool_sizes else None,
        'pool_hit_count': pool_hits,
        'loss_count': len(l),
        'final_loss_total': round(final_loss_total, 4) if final_loss_total is not None else None,
        'final_policy_entropy': round(final_policy_entropy, 4) if final_policy_entropy is not None else None,
    }


def plot_time_and_accept(tags, out_prefix):
    plt.figure()
    for tag in tags:
        rows = read_rows(f'./results/metrics_{tag}.csv', MAX_ITERS)
        if not rows:
            continue
        xs = [int(safe_float(r.get('iter'))) for r in rows]
        ys = [safe_float(r.get('iter_time_sec')) for r in rows]
        plt.plot(xs, ys, marker='o', label=tag)
    plt.xlabel('Iteration')
    plt.ylabel('Iteration Time (s)')
    plt.title('Iteration Time')
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'./results/curves/{out_prefix}_iter_time.png', dpi=150)
    plt.close()

    plt.figure()
    for tag in tags:
        rows = read_rows(f'./results/metrics_{tag}.csv', MAX_ITERS)
        if not rows:
            continue
        xs = [int(safe_float(r.get('iter'))) for r in rows]
        cum = []
        c = 0
        for r in rows:
            c += int(safe_float(r.get('accepted')))
            cum.append(c)
        plt.plot(xs, cum, marker='o', label=tag)
    plt.xlabel('Iteration')
    plt.ylabel('Cumulative Accepted Models')
    plt.title('Accepted Models Over Iterations')
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'./results/curves/{out_prefix}_accepted.png', dpi=150)
    plt.close()

    plt.figure()
    for tag in tags:
        rows = read_rows(f'./results/metrics_{tag}.csv', MAX_ITERS)
        if not rows:
            continue
        xs = [int(safe_float(r.get('iter'))) for r in rows]
        ys = []
        for r in rows:
            pw = int(safe_float(r.get('pwins')))
            nw = int(safe_float(r.get('nwins')))
            ys.append(nw / (pw + nw) if (pw + nw) > 0 else 0.0)
        plt.plot(xs, ys, marker='o', label=tag)
    plt.xlabel('Iteration')
    plt.ylabel('New Model Win Rate in Arena')
    plt.title('Arena New-Model Win Rate')
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'./results/curves/{out_prefix}_arena_winrate.png', dpi=150)
    plt.close()


def plot_loss(tags, out_name):
    plt.figure()
    for tag in tags:
        rows = read_rows(f'./results/losses_{tag}.csv', MAX_ITERS)
        if not rows:
            continue
        xs = list(range(1, len(rows) + 1))
        ys = [safe_float(r.get('loss_total')) for r in rows]
        plt.plot(xs, ys, marker='o', label=tag)
    plt.xlabel('Training Round')
    plt.ylabel('Total Loss')
    plt.title('Training Loss Comparison')
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'./results/curves/{out_name}', dpi=150)
    plt.close()


def plot_entropy():
    plt.figure()
    has_data = False
    for tag in ENTROPY_TAGS:
        rows = read_rows(f'./results/losses_{tag}.csv', MAX_ITERS)
        if not rows or 'policy_entropy' not in rows[0]:
            continue
        xs = list(range(1, len(rows) + 1))
        ys = [safe_float(r.get('policy_entropy')) for r in rows]
        plt.plot(xs, ys, marker='o', label=tag)
        has_data = True
    if has_data:
        plt.xlabel('Training Round')
        plt.ylabel('Policy Entropy (NNet output)')
        plt.title('Policy Entropy: Noise & Stability Ablation')
        plt.legend(fontsize=8)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('./results/curves/policy_entropy.png', dpi=150)
    plt.close()

    plt.figure()
    has_data = False
    for tag in ENTROPY_TAGS:
        rows = read_rows(f'./results/metrics_{tag}.csv', MAX_ITERS)
        if not rows or 'avg_target_entropy' not in rows[0]:
            continue
        xs = []
        ys = []
        for r in rows:
            v = r.get('avg_target_entropy')
            if v not in (None, '', 'None'):
                xs.append(int(safe_float(r.get('iter'))))
                ys.append(safe_float(v))
        if xs:
            plt.plot(xs, ys, marker='o', label=tag)
            has_data = True
    if has_data:
        plt.xlabel('Iteration')
        plt.ylabel('Target Policy Entropy (MCTS pi)')
        plt.title('MCTS Target Entropy: Noise & Stability Ablation')
        plt.legend(fontsize=8)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('./results/curves/target_entropy.png', dpi=150)
    plt.close()


def plot_stability_specific():
    plt.figure()
    has_data = False
    for tag in STABILITY_TAGS:
        rows = read_rows(f'./results/metrics_{tag}.csv', MAX_ITERS)
        if not rows or 'pool_size' not in rows[0]:
            continue
        xs = [int(safe_float(r.get('iter'))) for r in rows]
        ys = [int(safe_float(r.get('pool_size'))) for r in rows]
        plt.plot(xs, ys, marker='o', label=f'{tag} pool_size')
        has_data = True
    if has_data:
        plt.xlabel('Iteration')
        plt.ylabel('Opponent Pool Size')
        plt.title('History Opponent Pool Growth')
        plt.legend(fontsize=8)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('./results/curves/stability_pool_size.png', dpi=150)
    plt.close()


def summarize_eval():
    eval_summary = {}
    eval_md_lines = [
        '| Tag | Opponent | Wins | Losses | Draws | Win Rate | First | Second | Mean±Std |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|'
    ]
    for tag in ALL_TAGS:
        path = f'./results/eval_fixed_{tag}_swapped.json'
        if not os.path.isfile(path):
            continue
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        eval_summary[tag] = data
        opponents = data.get('opponents', {})
        for opp_name, opp_stats in opponents.items():
            total = opp_stats.get('total', {})
            first = opp_stats.get('first', {})
            second = opp_stats.get('second', {})
            mean = opp_stats.get('win_rate_mean', 0.0)
            std = opp_stats.get('win_rate_std', 0.0)
            eval_md_lines.append(
                f"| {tag} | {opp_name} | {total.get('wins', 0)} | {total.get('losses', 0)} | "
                f"{total.get('draws', 0)} | {total.get('win_rate', 0.0)} | "
                f"{first.get('win_rate', 0.0)} | {second.get('win_rate', 0.0)} | {mean:.3f}±{std:.3f} |"
            )

    with open('./results/eval_summary.json', 'w', encoding='utf-8') as f:
        json.dump(eval_summary, f, indent=2, ensure_ascii=False)
    with open('./results/eval_summary.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(eval_md_lines) + '\n')


def main():
    os.makedirs('./results/curves', exist_ok=True)

    # 全部 tag 的总览图
    plot_time_and_accept(ALL_TAGS, 'all')
    plot_loss(ALL_TAGS, 'loss.png')

    # 兼容旧报告引用的文件名：核心与噪声主图
    plt.figure()
    for tag in CORE_TAGS + ['dir_k8']:
        rows = read_rows(f'./results/metrics_{tag}.csv', MAX_ITERS)
        if not rows:
            continue
        xs = [int(safe_float(r.get('iter'))) for r in rows]
        ys = [safe_float(r.get('iter_time_sec')) for r in rows]
        plt.plot(xs, ys, marker='o', label=tag)
    plt.xlabel('Iteration')
    plt.ylabel('Iteration Time (s)')
    plt.title('Iteration Time: Baseline vs Parallel MCTS')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/curves/iter_time.png', dpi=150)
    plt.close()

    plt.figure()
    for tag in CORE_TAGS + ['dir_k8']:
        rows = read_rows(f'./results/metrics_{tag}.csv', MAX_ITERS)
        if not rows:
            continue
        xs = [int(safe_float(r.get('iter'))) for r in rows]
        cum = []
        c = 0
        for r in rows:
            c += int(safe_float(r.get('accepted')))
            cum.append(c)
        plt.plot(xs, cum, marker='o', label=tag)
    plt.xlabel('Iteration')
    plt.ylabel('Cumulative Accepted Models')
    plt.title('Accepted Models Over Iterations')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/curves/accepted.png', dpi=150)
    plt.close()

    plt.figure()
    for tag in CORE_TAGS + ['dir_k8']:
        rows = read_rows(f'./results/metrics_{tag}.csv', MAX_ITERS)
        if not rows:
            continue
        xs = [int(safe_float(r.get('iter'))) for r in rows]
        ys = []
        for r in rows:
            pw = int(safe_float(r.get('pwins')))
            nw = int(safe_float(r.get('nwins')))
            ys.append(nw / (pw + nw) if (pw + nw) > 0 else 0.0)
        plt.plot(xs, ys, marker='o', label=tag)
    plt.xlabel('Iteration')
    plt.ylabel('New Model Win Rate in Arena')
    plt.title('Arena New-Model Win Rate')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/curves/arena_winrate.png', dpi=150)
    plt.close()

    # 稳定性消融单独对比图
    plot_time_and_accept(['dir_k8'] + STABILITY_TAGS, 'stability')
    plot_entropy()
    plot_stability_specific()

    # 汇总表
    summaries = []
    for tag in ALL_TAGS:
        s = summarize(tag)
        if s:
            summaries.append(s)

    with open('./results/experiment_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)

    with open('./results/experiment_summary.md', 'w', encoding='utf-8') as f:
        f.write(
            '| Tag | Iters | Total Time (s) | Avg Iter Time (s) | Accepted | New Win Rate | '
            'Last Target Entropy | Final Pool Size | Pool Hits | Final Loss | Final Policy Entropy |\n'
        )
        f.write('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n')
        for s in summaries:
            f.write(
                f"| {s['tag']} | {s['iters']} | {s['total_time_sec']} | {s['avg_iter_time_sec']} | "
                f"{s['accepted_count']} | {s['new_win_rate']} | {s['last_target_entropy']} | "
                f"{s['final_pool_size']} | {s['pool_hit_count']} | {s['final_loss_total']} | "
                f"{s['final_policy_entropy']} |\n"
            )

    summarize_eval()
    print('Saved curves to ./results/curves/')
    print('Saved ./results/experiment_summary.md and ./results/eval_summary.md')


if __name__ == '__main__':
    main()
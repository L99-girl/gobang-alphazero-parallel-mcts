import csv
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TAGS = ['baseline', 'parallel_k4', 'parallel_k8']
ENTROPY_TAGS = ['ctrl_k8', 'dir_k8']
MAX_ITERS = 20


def read_rows(path, max_rows=None):
    if not os.path.isfile(path):
        return []
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if max_rows is not None:
        rows = rows[:max_rows]
    return rows


def summarize(tag):
    m = read_rows(f'./results/metrics_{tag}.csv', MAX_ITERS)
    l = read_rows(f'./results/losses_{tag}.csv', MAX_ITERS)
    if not m:
        return None

    times = [float(r['iter_time_sec']) for r in m]
    acc = [int(r['accepted']) for r in m]
    pw = sum(int(r['pwins']) for r in m)
    nw = sum(int(r['nwins']) for r in m)
    dr = sum(int(r['draws']) for r in m)

    ent_col = None
    if 'avg_target_entropy' in m[0] and m[0]['avg_target_entropy'] not in (None, ''):
        ent_col = [float(r['avg_target_entropy']) for r in m if r.get('avg_target_entropy') not in (None, '')]

    return {
        'tag': tag,
        'iters': len(m),
        'total_time_sec': round(sum(times), 2),
        'avg_iter_time_sec': round(sum(times) / len(times), 2),
        'accepted_count': sum(acc),
        'total_pwins': pw,
        'total_nwins': nw,
        'total_draws': dr,
        'new_win_rate': round(nw / (pw + nw), 4) if (pw + nw) > 0 else 0.0,
        'last_target_entropy': round(ent_col[-1], 4) if ent_col else None,
        'loss_count': len(l),
    }


def plot_all():
    os.makedirs('./results/curves', exist_ok=True)
    summaries = []

    plt.figure()
    for tag in TAGS:
        rows = read_rows(f'./results/metrics_{tag}.csv', MAX_ITERS)
        if not rows:
            continue
        xs = [int(r['iter']) for r in rows]
        ys = [float(r['iter_time_sec']) for r in rows]
        plt.plot(xs, ys, marker='o', label=tag)
    plt.xlabel('Iteration')
    plt.ylabel('Iteration Time (s)')
    plt.title('Iteration Time: Baseline vs Parallel MCTS')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/curves/iter_time.png', dpi=150)
    plt.close()

    plt.figure()
    for tag in TAGS:
        rows = read_rows(f'./results/metrics_{tag}.csv', MAX_ITERS)
        if not rows:
            continue
        xs = [int(r['iter']) for r in rows]
        cum = []
        c = 0
        for r in rows:
            c += int(r['accepted'])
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
    for tag in TAGS:
        rows = read_rows(f'./results/losses_{tag}.csv', MAX_ITERS)
        if not rows:
            continue
        xs = list(range(1, len(rows) + 1))
        ys = [float(r['loss_total']) for r in rows]
        plt.plot(xs, ys, marker='o', label=tag)
    plt.xlabel('Training Round')
    plt.ylabel('Total Loss')
    plt.title('Training Loss Comparison')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/curves/loss.png', dpi=150)
    plt.close()

    plt.figure()
    for tag in TAGS:
        rows = read_rows(f'./results/metrics_{tag}.csv', MAX_ITERS)
        if not rows:
            continue
        xs = [int(r['iter']) for r in rows]
        ys = []
        for r in rows:
            pw, nw = int(r['pwins']), int(r['nwins'])
            ys.append(nw / (pw + nw) if (pw + nw) > 0 else 0.0)
        plt.plot(xs, ys, marker='o', label=tag)
    plt.xlabel('Iteration')
    plt.ylabel('New Model Win Rate in Arena')
    plt.title('Arena New-Model Win Rate')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/curves/arena_winrate.png', dpi=150)
    plt.close()

    # Policy entropy from network output in losses_*.csv
    plt.figure()
    for tag in ENTROPY_TAGS:
        rows = read_rows(f'./results/losses_{tag}.csv', MAX_ITERS)
        if not rows or 'policy_entropy' not in rows[0]:
            continue
        xs = list(range(1, len(rows) + 1))
        ys = [float(r['policy_entropy']) for r in rows]
        plt.plot(xs, ys, marker='o', label=tag)
    plt.xlabel('Training Round')
    plt.ylabel('Policy Entropy (NNet output)')
    plt.title('Policy Entropy: ctrl_k8 vs dir_k8')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/curves/policy_entropy.png', dpi=150)
    plt.close()

    # Target entropy from metrics_*.csv
    plt.figure()
    for tag in ENTROPY_TAGS:
        rows = read_rows(f'./results/metrics_{tag}.csv', MAX_ITERS)
        if not rows or 'avg_target_entropy' not in rows[0]:
            continue
        xs = [int(r['iter']) for r in rows]
        ys = [float(r['avg_target_entropy']) for r in rows]
        plt.plot(xs, ys, marker='o', label=tag)
    plt.xlabel('Iteration')
    plt.ylabel('Target Policy Entropy (MCTS π)')
    plt.title('MCTS Target Entropy: ctrl_k8 vs dir_k8')
    plt.legend()
    plt.grid(True)
    plt.savefig('./results/curves/target_entropy.png', dpi=150)
    plt.close()

    for tag in TAGS + ENTROPY_TAGS:
        s = summarize(tag)
        if s:
            summaries.append(s)

    with open('./results/experiment_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)

    with open('./results/experiment_summary.md', 'w', encoding='utf-8') as f:
        f.write('| Tag | Iters | Total Time (s) | Avg Iter Time (s) | Accepted | New Win Rate | Last Target Entropy |\n')
        f.write('|---|---:|---:|---:|---:|---:|---:|\n')
        for s in summaries:
            f.write(
                f"| {s['tag']} | {s['iters']} | {s['total_time_sec']} | {s['avg_iter_time_sec']} | "
                f"{s['accepted_count']} | {s['new_win_rate']} | {s['last_target_entropy']} |\n"
            )

    print('Saved curves to ./results/curves/')


if __name__ == '__main__':
    plot_all()
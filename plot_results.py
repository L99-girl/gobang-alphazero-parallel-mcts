import csv
import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TAGS = ['baseline', 'parallel_k4', 'parallel_k8']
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
        'loss_count': len(l),
    }


def plot_all():
    os.makedirs('./results/curves', exist_ok=True)
    summaries = []

    # 1. Iteration time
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

    # 2. Cumulative accepted models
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

    # 3. Training loss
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

    # 4. Per-iteration new-model win rate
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

    # Summary json / md
    for tag in TAGS:
        s = summarize(tag)
        if s:
            summaries.append(s)

    with open('./results/experiment_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)

    with open('./results/experiment_summary.md', 'w', encoding='utf-8') as f:
        f.write('| Tag | Iters | Total Time (s) | Avg Iter Time (s) | Accepted | New/PWins+NWins | New Win Rate |\n')
        f.write('|---|---:|---:|---:|---:|---:|---:|\n')
        for s in summaries:
            f.write(
                f"| {s['tag']} | {s['iters']} | {s['total_time_sec']} | {s['avg_iter_time_sec']} | "
                f"{s['accepted_count']} | {s['total_nwins']}/{s['total_pwins'] + s['total_nwins']} | {s['new_win_rate']} |\n"
            )

    print('Saved curves to ./results/curves/')
    for s in summaries:
        print(s)


if __name__ == '__main__':
    plot_all()
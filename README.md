# Gobang AlphaZero with Parallel MCTS & Virtual Loss

基于 `suragnair/alpha-zero-general` 的 PyTorch 复现与改进：在 6×6 四子连珠五子棋上完成 AlphaZero 自博弈训练闭环，并实现**批量并行 MCTS + Virtual Loss** 搜索以提升自博弈吞吐。

## 核心结果（6×6 棋盘、4 子连珠、20 轮、seed=42）

| 配置 | 总训练耗时 (s) | 平均每轮 (s) | 相对基线 | 接受新模型 | 固定对手胜率 (Random / Greedy) |
|---|---:|---:|---:|---:|---:|
| Baseline（单线程 MCTS） | 554.14 | 27.71 | 1.00× | 14 / 20 | 100% (50/50) / 94.0% (47/50) |
| Parallel MCTS (k=4) | 338.47 | 16.92 | 1.64× | 9 / 20 | — |
| **Parallel MCTS (k=8)** | **300.41** | **15.02** | **1.84×** | **14 / 20** | **100% (50/50) / 96.0% (48/50)** |

- 相同 20 轮训练下，`k=8` 并行 MCTS 总耗时减少 **45.8%**；
- Arena 新模型胜率 242/400 = **60.5%**，与基线 240/400 = 60.0% 基本持平，说明并行化未明显损失搜索质量；
- 所有组平局数为 0，胜负信号充分。

## 方法

1. **Gobang PyTorch 双头网络**：3 层 3×3 卷积（64 通道）+ 策略头（36 个落子 + 1 pass）+ 价值头 tanh。
2. **自博弈闭环**：MCTS 生成策略 π → 对局结果 z 作为价值标签 → 训练网络 → Arena 新旧模型对比，胜率 ≥ 0.55 才接受。
3. **批量并行 MCTS + Virtual Loss**：
   - 每批并行选择 k 条下降路径；
   - 对被选边施加 virtual loss（虚拟访问 +1、虚拟价值 -1）避免同批重复选同一路径；
   - 收集叶节点后用 `predict_batch` 一次神经网络推理；
   - 逆序回溯真实价值并清除 virtual loss。

## 快速开始

```bash
# 环境
python -m venv .venv
.venv\Scripts\activate
pip install torch numpy tqdm coloredlogs matplotlib

# 快速冒烟
python main.py --parallel --iters 2 --eps 10 --sims 25 --arena 10 --tag smoke

# 基线训练
python main.py --iters 20 --eps 20 --sims 50 --arena 20 --seed 42 --tag baseline

# 并行训练
python main.py --parallel --num_parallel 8 --iters 20 --eps 20 --sims 50 --arena 20 --seed 42 --tag parallel_k8

# 固定对手评估
python eval_fixed.py --checkpoint results/models/parallel_k8.pth.tar --sims 50 --games 50 --tag parallel_k8

# 画图与汇总
python plot_results.py
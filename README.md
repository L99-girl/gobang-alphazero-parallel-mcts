# Gobang AlphaZero with Parallel MCTS & Virtual Loss

![CI](https://github.com/L99-girl/gobang-alphazero-parallel-mcts/actions/workflows/ci.yml/badge.svg)

基于 `suragnair/alpha-zero-general` 的 PyTorch 复现与改进：在 6×6 四子连珠五子棋上完成 AlphaZero 自博弈训练闭环，并实现**批量并行 MCTS + Virtual Loss** 搜索以提升自博弈吞吐，进一步完成严格评估、树复用剪枝、Dirichlet 噪声与策略熵监控、训练稳定性消融、参数量对齐网络结构消融、大棋盘候选点剪枝、多模型锦标赛 Elo 与 Gradio 交互演示。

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

## 严格评估与纯 MCTS 基准（swap sides + 3 seeds + Minimax）

固定先手评估会高估胜率，因此后续评估改为先后手各半、seed=42/43/44、每对手每 seed 20 局：

| 模型 | vs Random | vs Greedy | vs Minimax(depth=2) |
|---|---:|---:|---:|
| Baseline | 100% (60/60) | 75.0% (45/60) | 93.3% (56/60) |
| Parallel k8 | 100% (60/60) | 78.3% (47/60) | 93.3% (56/60) |

纯 MCTS 搜索基准（sims=50, repeats=10）：

| 配置 | 平均耗时 (ms) | 加速比 | 重复边比例 | 分布重叠 |
|---|---:|---:|---:|---:|
| Baseline | 83.745 | 1.00× | 0.000 | 1.000 |
| Parallel k=8 | 14.673 | 5.71× | 0.015 | 0.694 |
| No Virtual Loss k=8 | 10.084 | 8.31× | 0.857 | 0.143 |

无 Virtual Loss 时虽然最快，但 85.7% 的边重复、策略分布重叠仅 0.143，搜索多样性崩塌；Virtual Loss 用少量时间代价换回稳定搜索质量。

## MCTS 树跨步复用与子树剪枝

在 `MCTS.py` 中记录 `(s,a) -> next_s` 边拓扑，并实现 `prune_to_subtree(root_board)`：动作执行后把树剪到新根子树，避免父/兄弟分支长期累积。`Coach.py` 支持 `reuse_tree` 与 `prune_tree` 开关。

连续 MCTS 轨迹基准（6×6 四连，14 步上限，seed=123，k=8）：

| sims | 模式 | 总耗时 (ms) | 最大树节点 | 最终树节点 | 剪枝保留节点均值 | 分布重叠 |
|---:|---|---:|---:|---:|---:|---:|
| 50 | k8_no_reuse | 111.20 | 50 | 37 | — | 1.0000 |
| 50 | k8_reuse | 91.24 | 319 | 319 | — | 0.9233 |
| 50 | k8_reuse_prune | 97.02 | 58 | 38 | 4.67 | 0.9233 |
| 200 | k8_no_reuse | 640.03 | 200 | 24 | — | 1.0000 |
| 200 | k8_reuse | 622.62 | 1425 | 1425 | — | 0.8146 |
| 200 | k8_reuse_prune | 616.20 | 409 | 18 | 84.82 | 0.8475 |

结论：不剪枝时树节点随步数膨胀 6~7 倍；剪枝后最大树节点回落至 58~82（sims=50）/ 343~409（sims=200），同时 k8_reuse 相对 no_reuse 有约 1.22×（sims=50）/ 1.03×（sims=200）搜索耗时提升。小棋盘短对局下时间收益温和，主要价值在于控制树规模、降低字典查找与内存开销，并保持策略分布稳定。

## 根节点 Dirichlet 噪声与策略熵监控

在自博弈根节点对先验策略加入 `Dirichlet(alpha=0.3)` 噪声（`epsilon=0.25`），并记录网络输出策略熵与 MCTS 目标策略熵。

20 轮、seed=42、并行 k=8 消融（严格评估：先后手各半、3 seeds、每对手每 seed 20 局）：

| 模型 | vs Random | vs Greedy（先手/后手） | vs Minimax(depth=2) | 末期网络策略熵 |
|---|---:|---:|---:|---:|
| ctrl_k8（无噪声） | 100% | 91.7% (100% / 83.3%) | 93.3% | 2.476 |
| dir_k8（加噪声） | 100% | **98.3% (96.7% / 100%)** | **100%** | **2.591** |

加入噪声后策略熵下降更慢，搜索探索更充分，固定对手胜率与后手稳定性均明显提升。

## 训练稳定性：历史对手池与优先回放

在 `dir_k8`（并行 k=8 + 根节点 Dirichlet 噪声）基础上做 20 轮受控消融（seed=42）：

| Tag | 总耗时(s) | 接受模型 | Arena 胜率 | 池命中 | vs Greedy | vs Minimax(d2) |
|---|---:|---:|---:|---:|---:|---:|
| dir_k8 | 273.65 | 10 | 0.5675 | 0 | 98.3% | 100% |
| dir_pool_k8 | 282.91 | 11 | 0.5850 | 8 | 86.7% | 100% |
| dir_replay_k8 | 366.81 | 16 | 0.5950 | 0 | 81.7% | 98.3% |
| dir_pool_replay_k8 | 406.23 | 14 | 0.5925 | 7 | 98.3% | 100% |

- 历史对手池：从最近接受的 checkpoint 池随机采样对手，提升 Arena 接受率与新模型胜率，但单独使用时对简单 Greedy 对手方差增大；
- 优先回放：对最近 2 轮样本重复 2 次，接受模型数最高，但训练耗时增加约 34%；
- 两者结合可恢复 Greedy 98.3% / Minimax 100%，代价是约 1.48× 训练时间。小棋盘 20 轮下，Dirichlet 噪声仍是性价比最高的单项改进。

## 网络结构对齐消融：ResNet+SE vs Baseline CNN

在参数量严格对齐（703,526 vs 740,858，+5.31%）条件下，以 `dir_k8` 为控制组对比 20 轮：

| 模型 | 平均每轮(s) | 接受模型 | vs Greedy | vs Minimax(d2) |
|---|---:|---:|---:|---:|
| dir_k8 (3层CNN) | 13.68 | 10/20 | 98.3% | 100% |
| dir_res_k8 (Res+SE) | 16.23 | 13/20 | 88.3% | 78.3% |

结论：小棋盘 20 轮预算下，ResNet+SE 耗时增加约 18.6%，固定对手强度下降；容量优势需更大规模自博弈数据支撑。最终推荐配置仍为 `dir_k8`。

## 大棋盘扩展与候选点剪枝

支持 `--board_size`、`--win_len`、`--candidate_radius`。当 `candidate_radius > 0` 时，`getValidMoves` 仅保留已落子切比雪夫半径内的合法空位（空棋盘保留中心对称点），MCTS 选择循环改为 `np.flatnonzero(valids)`，避免在大棋盘上遍历大量非法动作。

搜索基准（sims=50，repeats=5，并行 k=8，固定 4 子中盘局面）：

| Board | Win | Radius | Valid Moves | Mean Time (ms) | Speedup vs r=0 | Top1 Agree | Dist Overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8x8 | 4 | 0 | 60 | 45.95 | 1.00× | 1.0 | 1.0000 |
| 8x8 | 4 | 1 | 12 | 15.73 | 2.92× | 0.0 | 0.1837 |
| 8x8 | 4 | 2 | 32 | 18.08 | 2.54× | 0.0 | 0.5102 |
| 9x9 | 5 | 0 | 77 | 20.23 | 1.00× | 1.0 | 1.0000 |
| 9x9 | 5 | 1 | 12 | 16.75 | 1.21× | 0.0 | 0.2041 |
| 9x9 | 5 | 2 | 32 | 18.47 | 1.10× | 0.0 | 0.4082 |

说明：
- 候选剪枝显著减少根分支数与单次搜索耗时：8x8 上 r=1 将合法动作从 60 降至 12，平均搜索耗时从 45.95 ms 降至 15.73 ms（2.92×）；9x9 上 r=1 从 77 降至 12，耗时从 20.23 ms 降至 16.75 ms（1.21×）。
- `top1_agreement` 与 `dist_overlap` 下降表明半径过小会带来明显的漏招/策略偏移风险（基准网络未加载训练权重，且 r=0 在 8x8 首次运行存在较大预热方差，std=60.48 ms）。
- 8×8 四连珠 + r=1 已完成 3 轮自博弈冒烟训练：接受 2 个新模型（iter 1: 6/4 接受，iter 3: 8/2 接受），单轮 4.38~18.05 s，证明大棋盘 + 剪枝 + 并行 MCTS 链路可用。

## 多模型锦标赛与 Elo 工具

`tournament.py` 支持模型 checkpoint 与脚本对手（Random / Greedy / Minimax）进行循环赛，自动交换先后手，并按成对胜负平统计计算 Elo 排名与可视化。

```bash
# 本地有 results/models/*.pth.tar 时
python tournament.py --models baseline,parallel_k8,dir_k8,dir_pool_replay_k8 --script_opponents random,greedy,minimax_d2 --games 4 --sims 25 --parallel --num_parallel 8

# 无权重/CI 环境：使用随机初始化模型 + 脚本对手做流水线验证
python tournament.py --models random_init_a,random_init_b --script_opponents random --games 2 --sims 2 --seed 42
```

输出：
- `results/tournament.csv`：逐局结果（p1/p2/先后手/winner/turns）；
- `results/tournament_elo.json`：Elo、排名、统计、对局摘要、配置；
- `results/tournament_elo.md`：Markdown 排名表与成对结果；
- `results/curves/tournament_elo.png`：Elo 柱状图；
- `results/curves/tournament_matrix.png`：成对得分矩阵热图。

说明：`.pth.tar` 被 `.gitignore` 忽略，克隆仓库后默认没有模型权重，工具会自动回退随机初始化并在输出 `warnings` 中提示；本地训练后把权重放到 `results/models/` 即可参与正式锦标赛。

## 交互式演示：Gradio + MCTS 热图

提供本地交互式演示，支持模型切换、人类先手/后手、合法落子选择、MCTS 访问热图、根节点价值与策略熵展示。

```bash
pip install gradio
python mcts_heatmap.py --example   # 生成示例热图
python app.py                     # 启动 http://127.0.0.1:7860
```

示例（`dir_k8`，6×6 四连珠，sims=50，并行 k=8）：

![MCTS Heatmap](results/curves/demo_mcts_heatmap.png)

热图说明：
- 棋盘图：`X` 为 1 方，`O` 为 -1 方，蓝框为最近一步；
- 热图：格子数字为根节点 MCTS 访问次数（未访问时显示先验概率），蓝框为 MCTS 首选动作；
- 标题显示根节点价值 `v` 与策略熵 `H`；`pass` 的访问与概率在信息栏显示；
- 模型文件缺失时自动回退随机初始化，方便克隆仓库直接体验。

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
```

## 测试与 CI

```bash
# 运行全部单元测试
python -m unittest discover -s tests -v

# 本地快速冒烟
python main.py --parallel --num_parallel 8 --dirichlet_noise --iters 1 --eps 4 --sims 10 --arena 4 --tag ci_smoke

# 参数量对齐检查
python param_count.py

# 重新生成所有曲线与汇总
python plot_results.py

# 8x8 四连珠 + 候选点剪枝冒烟
python main.py --board_size 8 --win_len 4 --candidate_radius 1 --parallel --num_parallel 8 --dirichlet_noise --dirichlet_alpha 0.3 --dirichlet_eps 0.25 --iters 3 --eps 10 --sims 25 --arena 10 --seed 42 --tag board8_r1_smoke

# 候选点剪枝搜索基准
python benchmark_candidate_pruning.py --boards 8:4,9:5 --radii 0,1,2 --sims 50 --repeats 5
```

GitHub Actions 在每次 push / PR 到 `main` 时自动执行：
1. 全仓库 Python 语法编译检查；
2. 单元测试（规则、候选剪枝、玩家、网络与 MCTS、参数量对齐、可视化、锦标赛 Elo）；
3. 参数对齐检查；
4. Gradio 界面构建检查；
5. MCTS 热图示例生成；
6. 多模型锦标赛与 Elo 冒烟测试；
7. 训练流水线冒烟测试；
8. 曲线与汇总生成。

## 项目结构

```text
gobang-alphazero-parallel-mcts/
├── gobang/
│   ├── GobangGame.py              # 规则、胜负判定、getScore、候选点剪枝
│   ├── GobangLogic.py             # 棋盘状态
│   ├── GobangPlayers.py           # Random / Human / Greedy / Minimax
│   └── pytorch/
│       ├── GobangNNet.py          # 策略-价值双头 CNN
│       ├── GobangResNNet.py       # 参数量对齐 ResNet+SE
│       └── NNet.py                # 训练、predict / predict_batch、checkpoint
├── MCTS.py                        # 单线程 + 批量并行 MCTS + Virtual Loss + 树剪枝 + Dirichlet
├── Coach.py                       # 自博弈 + Arena + 对手池 + 优先回放 + CSV 日志
├── Arena.py
├── main.py                        # 命令行入口（棋盘/剪枝/并行/噪声/稳定性/架构）
├── eval_fixed.py                  # 严格固定对手评估（swap sides + 多 seed + Minimax）
├── benchmark_mcts.py              # 纯 MCTS 搜索基准 + VL 消融
├── benchmark_tree_reuse.py        # 连续轨迹树复用/剪枝基准
├── benchmark_candidate_pruning.py # 大棋盘候选点剪枝基准
├── param_count.py                 # 参数量对齐检查
├── plot_results.py                # 曲线、汇总与评估总表
├── mcts_heatmap.py                # MCTS 热图分析与渲染
├── app.py                         # Gradio 交互演示
├── tournament.py                  # 多模型锦标赛与 Elo
├── tests/
│   ├── test_core.py
│   ├── test_visualization.py
│   └── test_tournament.py
├── results/
│   ├── metrics_*.csv
│   ├── losses_*.csv
│   ├── eval_fixed_*_swapped.json
│   ├── benchmark_*.csv / .json
│   ├── experiment_summary.md / .json
│   ├── eval_summary.md / .json
│   ├── param_alignment.md / .json
│   └── curves/
└── .github/workflows/ci.yml
```

## 关键修复与踩坑记录

- `numpy.ndarray.tostring()` 在 NumPy 2.x 移除 → 改为 `tobytes()`；
- 原仓库 Gobang 仅提供 Keras 实现 → 新增 PyTorch 网络与训练封装；
- 6×6 棋盘默认 5 连珠几乎全平局 → 改为 6×6、4 子连珠 `GobangGame(6, 4)`；
- `getGameEnded` 返回绝对棋子颜色导致胜负视角与 `Coach` 期望相反 → 改为 `board[w][h] * player`；
- `GreedyGobangPlayer` 依赖 `getScore` → 在 `GobangGame` 中补充启发式评分；
- 旧 `requirements.txt` 锁定 TensorFlow 2.9 / torch 1.11，与 Python 3.11 不兼容 → 仅保留 PyTorch 核心依赖；
- `dotdict.__getattr__` 缺键抛 `KeyError` 且 `__setattr__` 未写入字典 → 修复 `utils.py`，确保 `tag` 等参数同步到字典；
- 目标熵统计误用 `ex[2]`（价值标量）→ 改为 `ex[1]`（策略分布）；
- 树复用基准初版用随机合法走法导致 `prune_to_subtree` 找不到后继根 → 改为连续 MCTS 轨迹；
- `losses_default.csv` 命名问题 → 修复 tag 同步并重命名；
- 初始 push 423 MB 被 GitHub 拒绝 → orphan 分支重建干净历史，仅保留 Gobang 相关与结果；
- CI 无头环境绘图 → 强制 `matplotlib.use('Agg')` 并设置 `MPLBACKEND=Agg`。

## Limitations

- 实验主要使用 6×6、4 连珠小棋盘与单 seed（部分严格评估为 3 seeds），主要验证算法闭环与并行加速，不等价于标准 15×15 五子棋强度；
- 随训练轮次增加，经验队列增长导致单轮耗时上升，并行加速比会随迭代略有收窄；
- `k=4` 与 `k=8` 的对比显示并行度并非越大越好，过大的 k 在搜索质量上有轻微折衷；
- ResNet-SE 在 20 轮小预算下为负结果，容量优势需更大规模自博弈数据验证；
- 8×8 / 9×9 目前只完成候选剪枝搜索基准与 8×8 短轮次冒烟训练，尚未在更大棋盘上做完整 20 轮多 seed 消融；
- `.pth.tar` 权重不入库，克隆后需本地训练或提供权重才能复现固定对手评估与真实锦标赛。

## 致谢

基于 [suragnair/alpha-zero-general](https://github.com/suragnair/alpha-zero-general) 的框架与游戏接口。
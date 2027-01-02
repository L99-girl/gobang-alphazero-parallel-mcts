# Tournament Elo Ranking

Config: 6x6, win=4, radius=0, games_per_pair=4, sims=25, k=8, seed=42

| Rank | Player | Elo | Games | Wins | Losses | Draws | Win Rate |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | minimax_d2 | 1961.1 | 24 | 22 | 2 | 0 | 0.9167 |
| 2 | dir_pool_replay_k8 | 1663.9 | 24 | 15 | 9 | 0 | 0.6250 |
| 3 | greedy | 1653.0 | 24 | 15 | 9 | 0 | 0.6250 |
| 4 | dir_k8 | 1613.8 | 24 | 14 | 10 | 0 | 0.5833 |
| 5 | baseline | 1471.9 | 24 | 10 | 14 | 0 | 0.4167 |
| 6 | parallel_k8 | 1407.1 | 24 | 8 | 16 | 0 | 0.3333 |
| 7 | random | 729.2 | 24 | 0 | 24 | 0 | 0.0000 |

## Pairwise Results (p1_wins - p2_wins - draws)

| Pair | Result |
|---|---|
| baseline vs parallel_k8 | 4 - 0 - 0 |
| baseline vs dir_k8 | 1 - 3 - 0 |
| baseline vs dir_pool_replay_k8 | 1 - 3 - 0 |
| baseline vs random | 4 - 0 - 0 |
| baseline vs greedy | 0 - 4 - 0 |
| baseline vs minimax_d2 | 0 - 4 - 0 |
| parallel_k8 vs dir_k8 | 0 - 4 - 0 |
| parallel_k8 vs dir_pool_replay_k8 | 2 - 2 - 0 |
| parallel_k8 vs random | 4 - 0 - 0 |
| parallel_k8 vs greedy | 2 - 2 - 0 |
| parallel_k8 vs minimax_d2 | 0 - 4 - 0 |
| dir_k8 vs dir_pool_replay_k8 | 2 - 2 - 0 |
| dir_k8 vs random | 4 - 0 - 0 |
| dir_k8 vs greedy | 1 - 3 - 0 |
| dir_k8 vs minimax_d2 | 0 - 4 - 0 |
| dir_pool_replay_k8 vs random | 4 - 0 - 0 |
| dir_pool_replay_k8 vs greedy | 2 - 2 - 0 |
| dir_pool_replay_k8 vs minimax_d2 | 2 - 2 - 0 |
| random vs greedy | 0 - 4 - 0 |
| random vs minimax_d2 | 0 - 4 - 0 |
| greedy vs minimax_d2 | 0 - 4 - 0 |

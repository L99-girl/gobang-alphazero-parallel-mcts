| Tag | Iters | Total Time (s) | Avg Iter Time (s) | Accepted | New Win Rate | Last Target Entropy | Final Pool Size | Pool Hits | Final Loss | Final Policy Entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 20 | 554.14 | 27.71 | 14 | 0.6 | None | None | 0 | 2.1958 | None |
| parallel_k4 | 20 | 338.47 | 16.92 | 9 | 0.5625 | None | None | 0 | 2.4944 | None |
| parallel_k8 | 20 | 300.41 | 15.02 | 14 | 0.605 | None | None | 0 | 3.4085 | None |
| ctrl_k8 | 20 | 267.61 | 13.38 | 11 | 0.53 | 1.9737 | None | 0 | 2.7903 | 2.4758 |
| dir_k8 | 20 | 273.65 | 13.68 | 10 | 0.5675 | 1.9382 | None | 0 | 3.001 | 2.5913 |
| dir_pool_k8 | 20 | 282.91 | 14.15 | 11 | 0.585 | 1.863 | 5 | 8 | 2.865 | 2.5124 |
| dir_replay_k8 | 20 | 366.81 | 18.34 | 16 | 0.595 | 1.9262 | 0 | 0 | 2.9346 | 2.5705 |
| dir_pool_replay_k8 | 20 | 406.23 | 20.31 | 14 | 0.5925 | 1.8637 | 5 | 7 | 2.9165 | 2.5563 |
| dir_res_k8 | 20 | 324.56 | 16.23 | 13 | 0.56 | 1.9175 | 0 | 0 | 2.9621 | 2.5745 |

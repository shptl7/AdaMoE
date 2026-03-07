Targeted and uniform dropout drop the same expected number of experts.

| delta | Pruning ranking (4 removed) | Targeted PPL | Uniform PPL | p |
|---|---|---|---|---|
| 0.1 | unpruned | 35.84 ± 0.10 | 35.88 ± 0.03 | 0.494 |
| 0.1 | least-critical | 42.20 ± 0.52 | 44.46 ± 0.37 | 0.0051 |
| 0.1 | least-used | 42.24 ± 0.46 | 44.40 ± 0.83 | 0.0272 |
| 0.1 | random | 52.68 ± 0.87 | 47.47 ± 0.69 | 0.0015 |
| 0.1 | most-critical | 64.78 ± 1.59 | 50.00 ± 2.15 | 0.0010 |
| 0.5 | unpruned | 37.73 ± 0.03 | 37.80 ± 0.24 | 0.665 |
| 0.5 | least-critical | 38.71 ± 0.02 | 41.51 ± 0.14 | 0.0006 |
| 0.5 | least-used | 38.71 ± 0.02 | 41.27 ± 0.31 | 0.0045 |
| 0.5 | random | 48.98 ± 2.02 | 41.99 ± 0.19 | 0.0258 |
| 0.5 | most-critical | 68.01 ± 7.38 | 42.57 ± 0.74 | 0.0259 |

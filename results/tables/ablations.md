Random pruning is averaged over 5 draws per seed.

| Variant | Seeds | Val PPL | +% least-critical, 2 | +% least-critical, 4 | +% random, 2 | +% most-critical, 2 |
|---|---|---|---|---|---|---|
| Standard MoE (all off) | 3 | 35.34 ± 0.20 | 25.5 ± 0.9 | 86.5 ± 4.7 | 33.1 ± 0.8 | 39.9 ± 6.0 |
| AdaMoE (all on) | 3 | 35.84 ± 0.10 | 4.7 ± 0.3 | 17.7 ± 1.2 | 16.1 ± 3.7 | 38.5 ± 2.2 |
| without routing bias | 2 | 35.77 ± 0.12 | 5.1 ± 0.2 | 19.1 ± 1.7 | 18.2 ± 4.3 | 38.4 ± 3.3 |
| without adaptive capacity | 2 | 35.97 ± 0.11 | 4.5 ± 0.2 | 17.9 ± 0.8 | 14.9 ± 3.6 | 36.5 ± 3.7 |
| without modified loss | 3 | 35.79 ± 0.09 | 5.7 ± 0.6 | 22.1 ± 2.1 | 14.0 ± 1.7 | 33.1 ± 1.4 |
| without expert dropout | 3 | 35.37 ± 0.08 | 20.0 ± 2.3 | 72.2 ± 2.8 | 33.1 ± 2.3 | 50.8 ± 6.8 |
| dropout not targeted (uniform) | 3 | 35.88 ± 0.03 | 8.0 ± 0.5 | 23.8 ± 1.0 | 10.8 ± 1.0 | 13.7 ± 1.4 |

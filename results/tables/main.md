AdaMoE vs standard MoE, 2 pruned: p = 0.0001.

| Model | Seeds | Total params (M) | Active params (M) | Val PPL | +% PPL, 2 pruned | +% PPL, 4 pruned | +% PPL, 2 pruned (zero mode) |
|---|---|---|---|---|---|---|---|
| Dense | 1 | 26.5 | 26.5 | 40.25 | n/a | n/a | n/a |
| Standard MoE | 3 | 59.5 | 31.2 | 35.34 ± 0.20 | 25.5 ± 0.9 | 86.5 ± 4.7 | 33.9 ± 1.9 |
| AdaMoE, no dropout | 3 | 59.5 | 31.2 | 35.37 ± 0.08 | 20.0 ± 2.3 | 72.2 ± 2.8 | 24.4 ± 2.9 |
| AdaMoE | 3 | 59.5 | 31.2 | 35.84 ± 0.10 | 4.7 ± 0.3 | 17.7 ± 1.2 | 7.2 ± 0.6 |

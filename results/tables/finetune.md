After 40M tokens, AdaMoE vs standard MoE: 2 pruned p = 0.123, 4 pruned p = 0.0075. Without fine-tuning, AdaMoE at delta 0.5 with 4 pruned (38.71) vs fine-tuned standard MoE: p = 0.053, vs fine-tuned AdaMoE (delta 0.1): p = 0.071. AdaMoE at delta 0.2 with 2 pruned (37.31) vs fine-tuned standard MoE: p = 0.033.

| Model | Experts pruned | No fine-tune | 10M tokens | 20M tokens | 40M tokens |
|---|---|---|---|---|---|
| Standard MoE | 0 | 35.34 ± 0.20 | 36.15 ± 0.20 | 35.81 ± 0.18 | 35.01 ± 0.19 |
| Standard MoE | 2 | 44.34 ± 0.23 | 38.72 ± 0.26 | 37.86 ± 0.24 | 36.74 ± 0.24 |
| Standard MoE | 4 | 65.76 ± 1.41 | 42.90 ± 0.40 | 41.12 ± 0.35 | 39.49 ± 0.33 |
| AdaMoE | 0 | 35.84 ± 0.10 | 36.63 ± 0.11 | 36.29 ± 0.11 | 35.49 ± 0.10 |
| AdaMoE | 2 | 37.49 ± 0.22 | 37.77 ± 0.17 | 37.30 ± 0.18 | 36.41 ± 0.15 |
| AdaMoE | 4 | 42.12 ± 0.56 | 40.19 ± 0.29 | 39.35 ± 0.28 | 38.23 ± 0.23 |

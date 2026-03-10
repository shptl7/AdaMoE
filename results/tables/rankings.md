Which experts to remove: percent perplexity increase with 2 of 8 removed per layer.

| Model | Seeds | +% least-critical, 2 | +% least-used, 2 | +% random, 2 | +% most-critical, 2 |
|---|---|---|---|---|---|
| Standard MoE | 3 | 25.5 ± 0.9 | 40.5 ± 3.1 | 33.1 ± 0.8 | 39.9 ± 6.0 |
| AdaMoE, no dropout | 3 | 20.0 ± 2.3 | 20.0 ± 2.3 | 33.1 ± 2.3 | 50.8 ± 6.8 |
| AdaMoE, dropout 0.1 | 3 | 4.7 ± 0.3 | 5.0 ± 0.3 | 16.1 ± 3.7 | 38.5 ± 2.2 |
| Uniform dropout 0.1 | 3 | 8.0 ± 0.5 | 7.7 ± 0.3 | 10.8 ± 1.0 | 13.7 ± 1.4 |
| AdaMoE, dropout 0.5 | 3 | 0.1 ± 0.1 | 0.1 ± 0.1 | 11.7 ± 4.0 | 54.0 ± 13.7 |
| Uniform dropout 0.5 | 3 | 2.9 ± 0.2 | 2.8 ± 0.1 | 3.8 ± 0.5 | 4.8 ± 1.3 |

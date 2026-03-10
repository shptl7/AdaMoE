Step after which the set of 4 least-critical experts never changes again. Logs are sampled every 40 steps.

| Run (seed 42) | Last change, layer 2 | Last change, layer 3 | Last change, layer 4 | Last change, layer 5 | Overlap with final set at step 1000 |
|---|---|---|---|---|---|
| Standard MoE | 2650 | 610 | 850 | 1610 | 0.88 |
| AdaMoE, no dropout | 5850 | 5330 | 970 | 5850 | 0.88 |
| Uniform dropout 0.1 | 5850 | 5810 | 5570 | 5810 | 0.75 |
| AdaMoE, dropout 0.1 | 1170 | 1130 | 4730 | 2530 | 0.69 |
| AdaMoE, dropout 0.5 | 90 | 50 | 1010 | 290 | 0.94 |

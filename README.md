# AdaMoE: Criticality-Targeted Expert Dropout for Prunable Mixture-of-Experts

> A from-scratch PyTorch Mixture-of-Experts transformer that estimates each expert's **criticality online during training** and drops the less critical experts more often, so that by the end of training the expendable experts are known and can be **removed without fine-tuning**.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
![Built from scratch](https://img.shields.io/badge/built%20from%20scratch-no%20HF%20Trainer-8a2be2)
[![Tests](https://github.com/shptl7/AdaMoE/actions/workflows/tests.yml/badge.svg)](https://github.com/shptl7/AdaMoE/actions/workflows/tests.yml)

## TL;DR

MoE models must keep every expert in memory, but experts are far from equally important. AdaMoE tracks how critical each expert is while training (`gradient magnitude ÷ utilization`, EMA-smoothed) and uses that estimate to target **expert dropout** at the less critical experts. On a 59.5M-parameter MoE (31.2M active) trained on 387M tokens, with 3 seeds:

- **Pruning becomes cheap.** Removing the 2 least-critical of 8 experts in every MoE layer raises perplexity by **4.7%** for AdaMoE against **25.5%** for a standard MoE (p = 0.0001). The unpruned model pays 1.4%.
- **Only the dropout matters.** The other three criticality-driven mechanisms (routing bias, adaptive capacity, a reweighted balance loss) have no measurable effect on pruning.
- **Dropout strength is a dial.** At δ = 0.5, removing **half** of the experts costs **2.6%** with no fine-tuning, lower than a pruned standard MoE reaches after fine-tuning on 40M tokens (38.71 against 39.49, p = 0.053). The unpruned model pays 6.8%.
- **The targeting matters.** Uniform dropout at the same rate leaves 41.27 perplexity with half the experts removed, against 38.71.

The full write-up is in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md), with a LaTeX version in [`report/`](report/).

![Pruning robustness](assets/pruning_robustness.png)

## The method

AdaMoE adds an online criticality estimator and four mechanisms that use it on top of a standard top-k MoE. Each mechanism can be switched off for ablation.

- **Criticality estimator.** For each expert *i*, track `criticality_i = grad_norm_i / (utilization_i + ε)` with EMAs, min-max normalized per layer. An expert is critical if the loss is sensitive to its output relative to the traffic it handles.
- **Targeted expert dropout** (the part that matters). During training, drop expert *i* with probability `p_i = δ · (1 − criticality_i)`: the least critical expert is dropped with probability δ and the most critical is never dropped.
- **Routing bias.** A small learned MLP turns the criticality vector into a bias on the router logits.
- **Adaptive capacity.** `capacity_i = C · (N·k/E) · (1 + β · criticality_i)`, so critical experts accept more tokens.
- **Modified balance loss.** `L = α · E · Σ_i w_i · f_i · p_i` with `w_i = 1 / (1 + γ · criticality_i)`, so imbalance toward critical experts costs less.

At evaluation, pruning removes the k least-critical experts from every MoE layer and masks them out of the router, so tokens re-route to the surviving experts.

## Architecture

```mermaid
flowchart TB
    A["Input tokens"] --> B["Token embedding<br/>32K vocab &rarr; 384 dim"]
    B --> C["Layers 0-1: Dense<br/>Attention + SwiGLU FFN"]
    C --> D["Layers 2-5: Adaptive MoE<br/>Attention + criticality-aware MoE<br/>(8 experts, top-2)"]
    D --> E["Layers 6-7: Dense<br/>Attention + SwiGLU FFN"]
    E --> F["RMSNorm &rarr; LM head"]
    F --> G["Logits"]
    CE["Criticality estimator<br/>grad-norm &divide; utilization, EMA"]
    D -. "per-expert grad norms" .-> CE
    CE -. "targeted expert dropout" .-> D
```

## Results

All models train on the same 387M tokens of SlimPajama-6B. Pruning numbers are in mask mode (tokens re-route to surviving experts), mean ± std over 3 seeds. Every number below is generated from [`results/`](results/) by `scripts/make_report_figures.py`.

| Model | Total params | Active params | Val PPL | +% PPL, 2 of 8 pruned | +% PPL, 4 of 8 pruned |
|---|---:|---:|---:|---:|---:|
| Dense (1 seed) | 26.5M | 26.5M | 40.25 | n/a | n/a |
| Standard MoE | 59.5M | 31.2M | 35.34 ± 0.20 | 25.5 ± 0.9 | 86.5 ± 4.7 |
| AdaMoE without dropout | 59.5M | 31.2M | 35.37 ± 0.08 | 20.0 ± 2.3 | 72.2 ± 2.8 |
| **AdaMoE** (δ = 0.1) | 59.5M | 31.2M | 35.84 ± 0.10 | **4.7 ± 0.3** | **17.7 ± 1.2** |

**Dropout strength.** Each increase in δ costs some unpruned perplexity and makes pruning cheaper. The best δ depends on how much you plan to prune: δ = 0.1 is best for light pruning, and δ = 0.5 for removing half the experts.

| Dropout | δ | Val PPL | PPL, 2 pruned | PPL, 4 pruned |
|---|---:|---:|---:|---:|
| none | 0 | 35.37 ± 0.08 | 42.43 ± 0.84 | 60.92 ± 1.05 |
| targeted | 0.1 | 35.84 ± 0.10 | 37.53 ± 0.22 | 42.20 ± 0.52 |
| targeted | 0.2 | 36.35 ± 0.04 | 37.31 ± 0.13 | 40.09 ± 0.52 |
| targeted | 0.5 | 37.73 ± 0.03 | 37.77 ± 0.01 | **38.71 ± 0.02** |
| uniform | 0.5 | 37.80 ± 0.24 | 38.94 ± 0.20 | 41.51 ± 0.14 |

![Dropout strength trade-off](assets/delta_tradeoff.png)

**Targeted against uniform dropout.** At the same drop rate, targeted dropout makes the low-criticality experts nearly free to remove and leaves the top experts essential. Uniform dropout spreads robustness evenly, which is safer if you prune blind but worse whenever you prune by a ranking.

![Targeted against uniform dropout](assets/targeted_vs_uniform.png)

The [technical report](TECHNICAL_REPORT.md) covers the full ablation table, the comparison with pruning followed by fine-tuning, the choice of pruning ranking, how criticality evolves during training, and the limitations (one model scale, perplexity only, memory savings but not compute savings).

## Built from scratch

- **Transformer core.** RoPE, SwiGLU FFN, RMSNorm, pre-norm blocks, weight tying, attention via `scaled_dot_product_attention`.
- **MoE.** Top-k router, softmax gating, token dispatch with per-expert capacity and token dropping, auxiliary load-balancing loss.
- **Online criticality.** Gradient-norm capture through backward hooks, bias-corrected EMA statistics, super-expert flagging.
- **Adaptive router.** Criticality bias, adaptive capacity, criticality-weighted balance loss, targeted and uniform expert dropout.
- **Training.** Dense, MoE and AdaMoE trainers with mixed precision, gradient accumulation, cosine schedule with warmup, checkpoint and resume, and an offline pipeline that trains from pre-tokenized token files.
- **Evaluation.** Perplexity, expert analysis, and a pruning-robustness benchmark with two pruning modes (masked or zeroed experts) and four rankings (least-critical, least-used, random, most-critical).
- **Experiments.** Kaggle notebooks that train four runs in parallel on 4× L4, re-evaluate checkpoints, and fine-tune pruned models.
- **Dashboard.** Streamlit app with the headline results, interactive pruning comparisons across all runs, and per-run routing and criticality views.
- **Tests.** pytest suite covering the transformer, MoE, adaptive routing, criticality, data loading and evaluation.

## Quickstart

```bash
git clone https://github.com/shptl7/AdaMoE.git
cd AdaMoE
pip install -r requirements.txt

# run the test suite (CPU, no downloads)
pytest tests/ -v

# smoke-test AdaMoE training (CPU, 100 steps)
python scripts/train_adamoe.py --variant full --run_name adamoe_smoke \
    --max_steps 100 --micro_batch_size 2 --gradient_accumulation_steps 1 \
    --no_wandb --no_compile

# regenerate the report's tables and figures from results/
python scripts/make_report_figures.py
```

[RUNBOOK.md](RUNBOOK.md) describes how the full experiments were run on Kaggle and how to reproduce them.

## Dashboard

The Streamlit dashboard opens on a **Home** page with the headline numbers and a guide to the rest.

- **Results** compares every model under both pruning modes and all four ways of choosing which experts to remove, with the dropout-strength trade-off and how much fine-tuning a standard MoE needs to catch up.
- **Routing Health**, **Expert Map** and **Criticality** look inside one training run: load balance, which experts carry the traffic, and how each expert's criticality develops.
- **Token Routing** routes your own text through a model when a checkpoint is available.

It reads the shipped results in `results/` out of the box, plus any runs you train locally into `logs/`.

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

![AdaMoE dashboard](assets/dashboard.png)

## Project structure

```
AdaMoE/
├── configs/              # dataclass training config + CLI overrides
├── src/
│   ├── model/            # transformer, router, experts, MoE, criticality, adaptive router
│   ├── training/         # data pipeline + dense/MoE/AdaMoE trainers
│   └── evaluation/       # eval harness, pruning robustness, expert analysis
├── scripts/              # training, data preparation, evaluation, report figures
├── notebooks/            # Kaggle notebooks: training, re-evaluation, fine-tuning
├── results/              # per-run evaluation summaries, headline-run logs, tables
├── assets/               # figures used by the README and the report
├── report/               # LaTeX version of the technical report
├── dashboard/            # Streamlit multi-page app
├── tests/                # pytest suite
├── TECHNICAL_REPORT.md   # full write-up
└── RUNBOOK.md            # how the experiments were run
```

## Citation

```bibtex
@misc{patel2026adamoe,
  title  = {AdaMoE: Criticality-Targeted Expert Dropout Makes Mixture-of-Experts Models Prunable Without Fine-Tuning},
  author = {Patel, Shrey},
  year   = {2026},
  url    = {https://github.com/shptl7/AdaMoE}
}
```

## License

Released under the [MIT License](LICENSE).

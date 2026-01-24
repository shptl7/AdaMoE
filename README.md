# AdaMoE — Adaptive Mixture-of-Experts with Super-Expert Protection

> A from-scratch PyTorch transformer that estimates each expert's **criticality online during training** and adapts routing to protect the handful of "super experts" a model can't afford to lose.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
![Built from scratch](https://img.shields.io/badge/built%20from%20scratch-no%20HF%20Trainer-8a2be2)
[![Tests](https://github.com/shptl7/AdaMoE/actions/workflows/tests.yml/badge.svg)](https://github.com/shptl7/AdaMoE/actions/workflows/tests.yml)

---

## TL;DR

Mixture-of-Experts models rely on a tiny minority of **critical experts** — research on "super experts" shows that pruning as few as 3 of 6,144 experts can collapse a model. Yet standard MoE training treats every expert identically and penalizes *any* load imbalance equally.

**AdaMoE** estimates expert criticality *online* — `gradient magnitude ÷ utilization`, EMA-smoothed — and uses it to protect critical experts through four coordinated mechanisms. The payoff is a model that is **more robust to expert pruning** at matched active-parameter count.

Everything here — the transformer, the router, the dispatch/capacity logic, the load-balancing loss, the online criticality estimator, the ablation harness, the evaluation suite, and the dashboard — is implemented **from scratch** (no Hugging Face `Trainer`, no `transformers` model classes).

## The method

AdaMoE adds four criticality-aware mechanisms on top of a standard top-k MoE:

1. **Criticality estimator** — per expert *i*, track `criticality_i = grad_magnitude_i / (utilization_i + ε)` via EMA. High gradient impact per unit of traffic ⇒ a critical expert.
2. **Adaptive capacity** — `capacity_i = C · (N_tokens · k / N_experts) · (1 + β · criticality_i)`. Critical experts get more token slots before overflow.
3. **Modified load-balancing loss** — `L = α · N · Σ_i (w_i · f_i · p_i)` with `w_i = 1 / (1 + γ · criticality_i)`. Imbalance toward critical experts is penalized less.
4. **Expert dropout** — drop non-critical experts with `p_i = δ · (1 − criticality_i)`, forcing redundancy while sparing the critical ones.

Every mechanism is independently toggleable via config flags, which drives a 7-way ablation table.

## Architecture

```mermaid
flowchart TB
    A["Input tokens"] --> B["Token embedding<br/>32K vocab &rarr; 1024 dim"]
    B --> C["Layers 0&ndash;2: Dense<br/>Attention + SwiGLU FFN"]
    C --> D["Layers 3&ndash;8: Adaptive MoE<br/>Attention + criticality-aware MoE<br/>(8 experts, top-2)"]
    D --> E["Layers 9&ndash;11: Dense<br/>Attention + SwiGLU FFN"]
    E --> F["RMSNorm &rarr; LM head"]
    F --> G["Logits"]
    CE["Criticality Estimator<br/>grad-norm &divide; utilization, EMA"]
    D -. "per-expert grad norms" .-> CE
    CE -. "online criticality" .-> D
```

## Built from scratch

- **Transformer core** — RoPE, SwiGLU FFN, RMSNorm, pre-norm blocks, weight tying, flash-attention via `scaled_dot_product_attention`.
- **MoE** — top-k router, softmax gating, token dispatch with per-expert **capacity** and token dropping, auxiliary **load-balancing loss**.
- **Online criticality** — gradient-norm capture via backward hooks, EMA statistics, adaptive super-expert thresholding.
- **Adaptive router** — criticality-biased gating, adaptive capacity, criticality-weighted balance loss, criticality-aware expert dropout.
- **Training** — dense / MoE / AdaMoE trainers with mixed precision, gradient accumulation, cosine schedule + warmup, checkpoint/resume.
- **Evaluation** — perplexity + downstream harness, expert specialization analysis, and a **pruning-robustness** benchmark.
- **Dashboard** — Streamlit app visualizing routing dynamics, criticality evolution, and super-expert behavior.
- **Tests** — pytest suite covering the transformer, MoE, adaptive routing, criticality, and evaluation.

## Results

> **Full training runs are in progress.** The tables below are pre-wired; reproduce the numbers yourself with the [runbook](RUNBOOK.md) (Kaggle-friendly, ~500M tokens per run).

| Model | Total params | Active params | Val PPL &darr; | Pruning robustness &uarr; |
|-------|-------------:|--------------:|---------------:|--------------------------:|
| Dense baseline           | — | — | — | n/a |
| MoE baseline             | — | — | — | — |
| **AdaMoE (full)**        | — | — | — | — |
| AdaMoE − expert dropout  | — | — | — | — |
| AdaMoE − modified loss   | — | — | — | — |
| AdaMoE − all (= MoE)     | — | — | — | — |

**Pruning-robustness curve** (perplexity vs. number of experts pruned) — the central result. Coming from the full runs; see [`RUNBOOK.md`](RUNBOOK.md).

<!-- ![Pruning robustness](assets/pruning_robustness.png) -->

## Quickstart

```bash
git clone https://github.com/shptl7/AdaMoE.git
cd AdaMoE
pip install -r requirements.txt

# run the fast test suite (CPU, no downloads)
pytest tests/test_model.py tests/test_moe.py tests/test_adamoe.py -v

# smoke-test AdaMoE training (CPU, 100 steps)
python scripts/train_adamoe.py --variant full --run_name adamoe_smoke \
    --max_steps 100 --micro_batch_size 2 --gradient_accumulation_steps 1 \
    --no_wandb --no_compile
```

See [`RUNBOOK.md`](RUNBOOK.md) for the full training recipe on free Kaggle GPUs.

## Dashboard

An interactive Streamlit dashboard visualizes training curves, expert utilization, live token routing, and criticality/super-expert dynamics.

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

<!-- ![AdaMoE dashboard](assets/dashboard.png) -->

## Project structure

```
AdaMoE/
├── configs/            # dataclass training config + CLI overrides
├── src/
│   ├── model/          # transformer, router, experts, MoE, criticality, adaptive router
│   ├── training/       # data pipeline + dense/MoE/AdaMoE trainers
│   └── evaluation/     # eval harness, expert analysis, results aggregation
├── scripts/            # training + evaluation + dashboard entry points
├── dashboard/          # Streamlit multi-page app
├── tests/              # pytest suite
└── RUNBOOK.md          # reproduce the results on free GPUs
```

## License

Released under the [MIT License](LICENSE).

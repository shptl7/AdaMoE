# Runbook: Reproducing the AdaMoE Experiments

This is how the results in the README and [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md) were produced. The runs trained on Kaggle with **4× NVIDIA L4** and the internet off. Each Kaggle session trains four runs in parallel, one per GPU, in about 2.5 hours.

The pipeline:

1. Tokenize the corpus once into flat token files.
2. Train runs with the training notebook.
3. Re-evaluate checkpoints with the re-evaluation notebook.
4. Fine-tune pruned checkpoints with the fine-tuning notebook.
5. Regenerate the tables and figures from `results/`.

## 1. Tokenize the corpus (once, with internet)

```bash
pip install -r requirements.txt
python scripts/prepare_data.py --out ../adamoe_tokens
```

This streams SlimPajama-6B (`DKYoon/SlimPajama-6B`), tokenizes it with the Llama 2 tokenizer (32K vocabulary), and writes `train.bin` (1B tokens), `val.bin` (5M tokens) and `meta.json`. Upload the folder as a Kaggle dataset. Training reads it whenever `--dataset_name` points at a directory that contains `train.bin`.

## 2. Upload the code

Zip the repository and upload it as a second Kaggle dataset. Each notebook finds the code copy it needs by content, so an older copy can stay attached.

## 3. Train: `notebooks/adamoe_kaggle_l4x4.ipynb`

Attach the token and code datasets, then set **Accelerator: GPU L4 ×4** and **Internet: off**. Set `WEEK` in the first code cell to pick that session's four runs, then run **Save Version → Save & Run All**.

The notebook runs these steps in order:

1. Unit tests.
2. A short smoke run of each planned run, which also measures throughput.
3. Training of all four runs in parallel, on a fixed budget of 387,383,296 tokens (5,911 steps of 65,536 tokens).
4. Evaluation of perplexity and pruning curves.
5. Export of `adamoe_week{N}.zip` and the final checkpoints.

| Week | Runs (variant, seed, δ if not 0.1) | Purpose |
|---|---|---|
| 1 | dense, baseline, full, no_dropout (seed 42) | First look; trained on 228M tokens and repeated in weeks 4 and 5 |
| 2 | no_bias, no_capacity, no_loss (42); full (43) | Ablations |
| 3 | baseline (43, 44); uniform_drop (42); full (44) | Seeds and the uniform-dropout control |
| 4 | baseline, full, no_dropout (42); uniform_drop (43) | Headline runs at the fixed budget |
| 5 | no_dropout (43); uniform_drop (44); dense (42); no_bias (43) | Seeds and the dense reference |
| 6 | no_dropout (44); no_capacity (43); no_loss (43, 44) | Seeds for the ablations |
| 7 | full at δ = 0.05, 0.2, 0.3, 0.5 (42) | Dropout-strength sweep |
| 8 | full at δ = 0.2 and 0.5 (43, 44) | Seeds for the best δ values |
| 9 | uniform_drop at δ = 0.5 (42, 43, 44) and δ = 0.2 (42) | Uniform control at strong dropout |

Week 2 trained on 384,630,784 tokens, before the budget was pinned. Weeks 3 to 9 use the fixed budget.

A single run outside Kaggle uses the same arguments, for example:

```bash
python scripts/train_adamoe.py --variant full --delta 0.5 --seed 42 \
    --run_name adamoe_full_d0.5_s42 --dataset_name ../adamoe_tokens \
    --max_seq_len 512 --micro_batch_size 32 --gradient_accumulation_steps 4 \
    --total_tokens 387383296 --warmup_steps 295 --dtype bfloat16 \
    --no_compile --no_wandb
```

## 4. Re-evaluate: `notebooks/adamoe_kaggle_reeval.ipynb`

Attach the token and code datasets and the checkpoints to evaluate. The checkpoints can be a dataset or a training notebook's output; they need one folder per run, each with `latest.pt`. For every checkpoint, the notebook measures validation perplexity and pruning curves (0 to 4 of 8 experts removed per MoE layer). It does this in both modes (mask and zero), for the least-critical, least-used and most-critical rankings and for 5 random draws. It takes about 16 minutes per checkpoint, four at a time. The JSONs it writes are the files in `results/reeval/`.

## 5. Fine-tune pruned models: `notebooks/adamoe_kaggle_finetune.ipynb`

Attach the token and code datasets and the baseline and full checkpoints (seeds 42 to 44). Each checkpoint is pruned of 0, 2 or 4 experts per layer (mask mode, least-critical first), fine-tuned for up to 40M tokens, and evaluated at 10M, 20M and 40M. The outputs are the files in `results/finetune/`.

## 6. Tables and figures

`results/` holds what the notebooks produced:

| Folder | Contents |
|---|---|
| `results/runs/` | Training notebook's evaluation of each run (zero-mode pruning), plus parameter counts |
| `results/reeval/` | Re-evaluation of each run in both pruning modes and all rankings |
| `results/finetune/` | Fine-tuning curves per run and number of experts pruned |
| `results/logs/` | Routing and criticality logs of five seed-42 runs, every 40 steps, for the dashboard and the analysis |
| `results/tables/` | Generated tables |

Regenerate the tables and the figures in `assets/` with:

```bash
python scripts/make_report_figures.py
```

To add new runs, copy their JSONs into the matching `results/` folder and run the script again.

## Local smoke test (CPU)

```bash
pytest tests/ -v
python scripts/train_adamoe.py --variant full --run_name adamoe_smoke \
    --max_steps 100 --micro_batch_size 2 --gradient_accumulation_steps 1 \
    --no_wandb --no_compile
```

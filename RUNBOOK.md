# Runbook — Reproducing AdaMoE Results on Free GPUs

This is the recipe for producing the perplexity table and pruning-robustness curve in the
README on a **free Kaggle T4/P100** session (also works on Colab). It is right-sized to
free-tier limits: ~500M tokens per run, fp16, no `torch.compile`, frequent checkpoints.

## Session setup (Kaggle)

1. New notebook → **Accelerator: GPU T4/P100**, **Internet: on**.
2. Clone and install:
   ```bash
   git clone https://github.com/shptl7/AdaMoE.git
   cd AdaMoE
   pip install -r requirements.txt
   ```
3. Persist `checkpoints/` and `logs/` to a Kaggle Dataset (or Google Drive on Colab) so
   they survive session restarts.

## Free-tier flags (use on every run)

- `--dtype float16` — T4/P100 do not support bf16.
- `--no_compile` — compile warm-up is slow and sessions are short.
- `--save_interval 500` — reconnects don't lose progress.
- `--total_tokens 500_000_000` — ~500M tokens, a realistic budget per run.
- `--no_wandb` — optional; the dashboard reads the JSONL logs regardless.
- Resume a run with `--run_name <name> --resume auto`.

## The runs

Run these in order. Each is resumable; re-launch with `--resume auto` after a reconnect.

```bash
# 1. Dense baseline
python scripts/train.py --run_name dense_baseline \
    --total_tokens 500_000_000 --micro_batch_size 8 --gradient_accumulation_steps 4 \
    --max_seq_len 512 --dtype float16 --no_compile --save_interval 500 --no_wandb

# 2. MoE baseline
python scripts/train_moe.py --run_name moe_baseline \
    --total_tokens 500_000_000 --micro_batch_size 8 --gradient_accumulation_steps 4 \
    --max_seq_len 512 --dtype float16 --no_compile --save_interval 500 --no_wandb

# 3. AdaMoE (full)
python scripts/train_adamoe.py --variant full --run_name adamoe_full \
    --total_tokens 500_000_000 --micro_batch_size 8 --gradient_accumulation_steps 4 \
    --max_seq_len 512 --dtype float16 --no_compile --save_interval 500 --no_wandb

# 4. Ablations (shorter, ~100M tokens each)
for V in no_dropout no_loss baseline; do
  python scripts/train_adamoe.py --variant $V --run_name adamoe_$V \
      --total_tokens 100_000_000 --micro_batch_size 8 --gradient_accumulation_steps 4 \
      --max_seq_len 512 --dtype float16 --no_compile --save_interval 500 --no_wandb
done
```

## Evaluation + plots

```bash
# Perplexity + downstream metrics for each run → eval_results/*.json
bash scripts/run_full_eval.sh

# Expert specialization + criticality analysis → analysis_output/*.json
python scripts/run_expert_analysis.py

# Ablation table
python scripts/run_ablations.py
```

The pruning-robustness evaluation writes per-run pruning curves; export the AdaMoE-vs-MoE
comparison plot to `assets/pruning_robustness.png`.

## Finishing the README

1. Copy `assets/pruning_robustness.png` into place and **uncomment** its image tag in `README.md`.
2. Screenshot the dashboard (`streamlit run dashboard/app.py`), save to `assets/dashboard.png`, and uncomment its tag.
3. Fill the perplexity/robustness table in `README.md` with the numbers from `eval_results/`.
4. Commit and push.

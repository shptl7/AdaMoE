# AdaMoE: Criticality-Targeted Expert Dropout Makes Mixture-of-Experts Models Prunable Without Fine-Tuning

Shrey Patel

## 1. Abstract

Mixture-of-Experts (MoE) language models are costly to serve because every expert has to sit in memory, even though some experts matter far more than others. This report asks whether training can make the unimportant experts both identifiable and removable by the time training ends, so that pruning needs no fine-tuning. AdaMoE estimates each expert's criticality online, as an EMA of its gradient magnitude divided by an EMA of its utilization, and feeds the estimate into four mechanisms: a routing bias, adaptive capacity, a criticality-weighted balance loss, and expert dropout that drops less critical experts more often. On a 59.5M-parameter MoE (31.2M active per token) trained on 387M tokens of SlimPajama, removing the 2 least-critical of 8 experts in every MoE layer raises validation perplexity by 4.7% for AdaMoE against 25.5% for a standard MoE (3 seeds, p = 0.0001), at a cost of 1.4% in unpruned perplexity. Ablations show that the targeted dropout accounts for the whole effect; the other three mechanisms have no measurable effect on pruning. The dropout strength δ acts as a dial: at δ = 0.5, removing half of the experts costs 2.6%, and the pruned model (38.71) is better than a pruned standard MoE after 40M tokens of fine-tuning (39.49, p = 0.053), at the price of 6.8% higher unpruned perplexity. A control with uniform dropout at the same rate shows that the targeting matters: it reaches 41.27 with half of the experts removed.

## 2. Introduction

Sparse MoE layers let a model hold many more parameters than it uses per token. The memory cost does not shrink with sparsity, though: every expert must be resident to serve any token. Expert pruning addresses this, but many methods are applied after training and need either a search over which experts to keep or fine-tuning to repair the damage. Recent work on "super experts" [8] shows that importance is highly concentrated: pruning 3 particular experts out of 6,144 in Qwen3-30B-A3B makes the model produce repetitive, uninformative output, which means experts differ widely in how much they matter.

If importance is that uneven, a model could be trained to make the uneven split explicit: concentrate the work in a few critical experts and keep the rest redundant enough to delete. LayerDrop [6] did this for whole transformer layers: training with layer-level dropout let layers be removed at inference without fine-tuning. This report applies the same idea at the level of experts, with the drop probability set per expert by an online estimate of how critical that expert is.

The project began as a broader method for protecting critical experts, with four mechanisms driven by the criticality estimate. The experiments narrowed it down: only the targeted expert dropout matters for pruning. The contributions are:

1. A from-scratch implementation of a top-2 MoE transformer with an online per-expert criticality estimator and four criticality-driven mechanisms, each of which can be switched off for ablation.
2. A controlled study at small scale (3 seeds, 387M tokens per run) showing that criticality-targeted expert dropout reduces the cost of removing 2 of 8 experts per layer from 25.5% to 4.7%, with the other three mechanisms contributing nothing measurable.
3. A sweep of the dropout strength δ that maps the trade-off between unpruned perplexity and prunability, and a matched-rate uniform dropout control showing that the targeting, not just the dropout, makes the least-critical experts expendable.
4. A comparison against pruning followed by fine-tuning, showing how many fine-tuning tokens a standard MoE needs to catch up.

## 3. Related Work

**Mixture-of-Experts.** Sparsely gated MoE layers [1] route each token to a few of many expert networks. GShard [2] and the Switch Transformer [3] scaled the approach and introduced the auxiliary load-balancing loss and expert capacity that this implementation also uses. Expert Choice routing [4] lets experts pick tokens instead, which balances load by construction. DeepSeekMoE [5] splits experts more finely and adds always-active shared experts to push experts to specialize. All of these treat experts symmetrically during training; AdaMoE instead treats them according to an online estimate of their importance.

**Expert importance and pruning.** Lu et al. [7] prune experts after training by choosing the subset that best reconstructs each layer's output, and skip experts dynamically at inference. Chen et al. [9] prune experts during task-specific fine-tuning, progressively dropping the less useful ones until a single expert remains. Su et al. [8] identify super experts through extreme activation outliers and show that removing them collapses the model. AdaMoE differs in when it acts: it changes pretraining so that pruning afterwards needs neither a search nor fine-tuning.

**Structured dropout for prunability.** Dropout [10] regularizes by randomly removing units. LayerDrop [6] removes whole layers during training and shows that the resulting model can be pruned to shallower sub-networks at inference without fine-tuning. Expert dropout in AdaMoE is the MoE counterpart, with one difference: the drop probability is not uniform but tied to each expert's criticality.

## 4. Method

### 4.1 Base model

The base model is a decoder-only transformer with rotary position embeddings [11], SwiGLU feed-forward blocks [12], RMSNorm [13] in a pre-norm layout, and an LM head tied to the token embeddings. Layers 2 to 5 of the 8 layers are MoE layers with 8 experts, each a SwiGLU block of the same size as the dense FFN, and top-2 routing. Routing uses a softmax gate with jitter noise (0.1) during training, a per-expert capacity of 1.25 × N·k/E tokens, and the standard auxiliary balance loss (coefficient 0.01). The criticality machinery below is added on top of this standard MoE, and every part of it can be switched off; with all of it off the model is numerically a standard MoE, which serves as the baseline.

### 4.2 Online criticality estimator

For each expert *i* in each MoE layer, a backward hook captures the norm of the gradient of the loss with respect to the expert's output. The estimator keeps bias-corrected exponential moving averages (decay 0.999) of this gradient norm, g_i, and of the expert's share of routed traffic, u_i, and defines

    criticality_i = g_i / (u_i + 1e-8)

followed by min-max normalization within the layer, so scores lie in [0, 1]. An expert is critical if the loss is sensitive to its output relative to how much traffic it handles. For the first 200 updates all scores are fixed at 1, so the mechanisms below stay inactive until the estimates settle. Experts more than 1.5 standard deviations above the layer mean are flagged as super experts for logging.

### 4.3 Criticality-driven mechanisms

1. **Routing bias.** A small MLP (8 to 16 to 8) maps the layer's criticality vector to an additive bias on the router logits. It is initialized to zero and learned with the rest of the model, and it is applied at evaluation as well as in training.
2. **Adaptive capacity.** `capacity_i = C · (N·k/E) · (1 + β · criticality_i)` with β = 0.3, so critical experts accept more tokens before overflow.
3. **Criticality-weighted balance loss.** `L_bal = α · E · Σ_i w_i · f_i · p_i` with `w_i = 1 / (1 + γ · criticality_i)` and γ = 1, so imbalance toward critical experts is penalized less.
4. **Targeted expert dropout.** In each training forward pass, each expert in each MoE layer is dropped independently with probability `p_i = δ · (1 − criticality_i)`, capped at 0.5, with δ = 0.1 by default. At least k experts are always kept. A token that was routed to a dropped expert loses that expert's gate weight, and its remaining gate weights are renormalized. The least critical expert in a layer is dropped with probability δ and the most critical one is never dropped.

The **uniform dropout control** (`uniform_drop`) uses the same expected number of dropped experts but gives every expert the same probability, the layer mean of `δ · (1 − criticality_i)`. It isolates the effect of targeting from the effect of dropout itself.

### 4.4 Pruning at evaluation

Pruning removes k of the 8 experts in every MoE layer, chosen by one of four rankings: least-critical (the method's ranking), least-used (lowest traffic EMA, the usual frequency heuristic), most-critical (a stress test), and random (averaged over 5 draws). Two pruning modes are evaluated:

- **Mask mode** removes the pruned experts from the router: their logits are set to −∞, tokens re-route to their best remaining experts, and capacity is spread over the survivors. This is how a deployed pruned model behaves, and all headline numbers use it.
- **Zero mode** zeroes the pruned experts' weights but leaves the router unchanged, so tokens routed to a pruned expert lose that share of their output. It is harsher and is reported for completeness.

Removing 2 experts per layer saves 9.4M parameters (16% of the model) and removing 4 saves 18.9M (32%): each expert has 3 × 384 × 1024 ≈ 1.18M parameters. Compute per token does not change, since every token still uses 2 experts.

## 5. Experimental Setup

**Data.** 1B training tokens and 5M validation tokens from SlimPajama-6B (`DKYoon/SlimPajama-6B`), tokenized once with the Llama 2 tokenizer (32K vocabulary, via the ungated TinyLlama copy) into flat uint16 files (`scripts/prepare_data.py`). Training samples random 512-token windows from the training file, with the window sequence seeded by the run seed.

**Models.** Hidden size 384, 6 attention heads, FFN size 1024, 8 layers, context 512, vocabulary 32,000. The MoE models have 59.5M total and 31.2M active parameters per token; the dense model, with every layer dense, has 26.5M.

**Training.** Every run uses the same token budget of 387,383,296 tokens: 5,911 optimizer steps of 65,536 tokens (micro-batch 32 × 4 accumulation steps × 512). AdamW (β = 0.9, 0.95, weight decay 0.1, gradient clipping 1.0), peak learning rate 3e-4 with 295 warmup steps and cosine decay to 3e-5, bf16 mixed precision. Four runs at a time trained in parallel on a Kaggle 4× NVIDIA L4 machine, one run per GPU, at 42K to 45K tokens per second, or about 2.5 hours per run. The four runs of the second batch (no_bias seed 42, no_capacity seed 42, no_loss seed 42, AdaMoE seed 43) trained on 384,630,784 tokens, 0.7% fewer, before the budget was pinned.

**Evaluation.** Validation perplexity uses 200 batches of 32 × 512 tokens (3.3M tokens). Pruning curves use 100 batches (1.6M tokens) per point. Pruning percentages are relative to each run's own unpruned perplexity on the same batches. Results are mean ± standard deviation over seeds 42, 43 and 44 unless stated otherwise; δ = 0.05, δ = 0.3 and uniform dropout at δ = 0.2 have one seed each, and the dense model has one. p-values are two-sided Welch t-tests over per-seed values.

**Reproducibility.** Every result in this report comes from the per-run files in `results/`. The tables, p-values and figures are generated from them by `scripts/make_report_figures.py`, which writes `results/tables/` and `assets/`. The Kaggle notebooks in `notebooks/` reproduce the runs; see `RUNBOOK.md`.

## 6. Results

### 6.1 Targeted dropout makes the least-critical experts removable

| Model | Seeds | Total params (M) | Active params (M) | Val PPL | +% PPL, 2 pruned | +% PPL, 4 pruned | +% PPL, 2 pruned (zero mode) |
|---|---|---|---|---|---|---|---|
| Dense | 1 | 26.5 | 26.5 | 40.25 | n/a | n/a | n/a |
| Standard MoE | 3 | 59.5 | 31.2 | 35.34 ± 0.20 | 25.5 ± 0.9 | 86.5 ± 4.7 | 33.9 ± 1.9 |
| AdaMoE, no dropout | 3 | 59.5 | 31.2 | 35.37 ± 0.08 | 20.0 ± 2.3 | 72.2 ± 2.8 | 24.4 ± 2.9 |
| AdaMoE | 3 | 59.5 | 31.2 | 35.84 ± 0.10 | 4.7 ± 0.3 | 17.7 ± 1.2 | 7.2 ± 0.6 |

*Table 1. Least-critical pruning, mask mode unless marked. AdaMoE vs standard MoE with 2 pruned: p = 0.0001.*

Both MoE models beat the dense model (35.34 against 40.25), though the dense model also has fewer active parameters (26.5M against 31.2M). Removing the 2 least-critical experts per layer costs a standard MoE 25.5% and AdaMoE 4.7%; removing 4 costs 86.5% and 17.7%. AdaMoE pays for this with 1.4% higher unpruned perplexity (35.84 against 35.34). Without its dropout, AdaMoE behaves almost like the standard MoE (20.0% with 2 pruned).

![Pruning robustness](assets/pruning_robustness.png)

*Figure 1. Perplexity increase as the least-critical experts are removed (mask mode, mean ± std over 3 seeds).*

### 6.2 Ablations: only the dropout matters

| Variant | Seeds | Val PPL | +% least-critical, 2 | +% least-critical, 4 | +% random, 2 | +% most-critical, 2 |
|---|---|---|---|---|---|---|
| Standard MoE (all off) | 3 | 35.34 ± 0.20 | 25.5 ± 0.9 | 86.5 ± 4.7 | 33.1 ± 0.8 | 39.9 ± 6.0 |
| AdaMoE (all on) | 3 | 35.84 ± 0.10 | 4.7 ± 0.3 | 17.7 ± 1.2 | 16.1 ± 3.7 | 38.5 ± 2.2 |
| without routing bias | 2 | 35.77 ± 0.12 | 5.1 ± 0.2 | 19.1 ± 1.7 | 18.2 ± 4.3 | 38.4 ± 3.3 |
| without adaptive capacity | 2 | 35.97 ± 0.11 | 4.5 ± 0.2 | 17.9 ± 0.8 | 14.9 ± 3.6 | 36.5 ± 3.7 |
| without modified loss | 3 | 35.79 ± 0.09 | 5.7 ± 0.6 | 22.1 ± 2.1 | 14.0 ± 1.7 | 33.1 ± 1.4 |
| without expert dropout | 3 | 35.37 ± 0.08 | 20.0 ± 2.3 | 72.2 ± 2.8 | 33.1 ± 2.3 | 50.8 ± 6.8 |
| dropout not targeted (uniform) | 3 | 35.88 ± 0.03 | 8.0 ± 0.5 | 23.8 ± 1.0 | 10.8 ± 1.0 | 13.7 ± 1.4 |

*Table 2. Mask mode. Random pruning is averaged over 5 draws per seed.*

Removing the routing bias, adaptive capacity or modified loss leaves the cost of pruning 2 experts between 4.5% and 5.7%, within about one point of the full model. Removing the dropout raises it to 20.0%. The three non-dropout mechanisms were designed to protect critical experts, and on this evidence they do not help pruning; they are kept in the code for completeness but are not part of the result. Making the dropout uniform instead of targeted raises the cost to 8.0%, which Section 6.4 examines at a stronger setting.

### 6.3 Dropout strength trades unpruned quality for prunability

| Dropout | δ | Seeds | Val PPL | PPL, 2 pruned | +%, 2 pruned | PPL, 4 pruned | +%, 4 pruned |
|---|---|---|---|---|---|---|---|
| targeted | 0.0 | 3 | 35.37 ± 0.08 | 42.43 ± 0.84 | 20.0 ± 2.3 | 60.92 ± 1.05 | 72.2 ± 2.8 |
| targeted | 0.05 | 1 | 35.66 | 38.11 | 6.7 | 44.64 | 25.0 |
| targeted | 0.1 | 3 | 35.84 ± 0.10 | 37.53 ± 0.22 | 4.7 ± 0.3 | 42.20 ± 0.52 | 17.7 ± 1.2 |
| targeted | 0.2 | 3 | 36.35 ± 0.04 | 37.31 ± 0.13 | 2.6 ± 0.2 | 40.09 ± 0.52 | 10.2 ± 1.3 |
| targeted | 0.3 | 1 | 36.89 | 37.66 | 1.9 | 39.24 | 6.2 |
| targeted | 0.5 | 3 | 37.73 ± 0.03 | 37.77 ± 0.01 | 0.1 ± 0.1 | 38.71 ± 0.02 | 2.6 ± 0.1 |
| uniform | 0.1 | 3 | 35.88 ± 0.03 | 38.77 ± 0.12 | 8.0 ± 0.5 | 44.46 ± 0.37 | 23.8 ± 1.0 |
| uniform | 0.2 | 1 | 36.42 | 38.67 | 6.1 | 42.96 | 17.9 |
| uniform | 0.5 | 3 | 37.80 ± 0.24 | 38.94 ± 0.20 | 2.9 ± 0.2 | 41.51 ± 0.14 | 9.8 ± 1.0 |

*Table 3. Mask mode, least-critical pruning. Targeted at δ = 0 is AdaMoE without dropout.*

Each increase in δ raises unpruned perplexity and lowers the cost of pruning. What matters in deployment is the perplexity after pruning, and the best δ depends on how much is pruned:

- **2 experts per layer:** δ = 0.1 and δ = 0.2 are statistically tied (37.53 against 37.31, p = 0.23), and δ = 0.5 is slightly worse than δ = 0.2 (37.77, p = 0.025). With its lower unpruned perplexity, δ = 0.1 is the better choice for light pruning.
- **4 experts per layer:** perplexity keeps improving up to δ = 0.5 (38.71, against 40.09 at δ = 0.2, p = 0.044, and 42.20 at δ = 0.1, p = 0.007). At δ = 0.5, removing half the experts costs 2.6%, with almost no variation across seeds.

The price of δ = 0.5 is an unpruned perplexity 6.8% above the standard MoE (37.73 against 35.34).

![Dropout strength trade-off](assets/delta_tradeoff.png)

*Figure 2. Unpruned against pruned perplexity for each dropout strength (labels give δ).*

### 6.4 Targeting matters at a matched drop rate

| δ | Pruning ranking (4 removed) | Targeted PPL | Uniform PPL | p |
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

*Table 4. Targeted and uniform dropout drop the same expected number of experts. Mask mode.*

At the same drop rate the two models have the same unpruned perplexity (37.73 against 37.80 at δ = 0.5, p = 0.67), so the comparison is clean. With half of the experts removed by a ranking, targeted dropout reaches 38.71, while the best ranking for uniform dropout reaches 41.27 (p = 0.005). The two kinds of dropout make different experts expendable. Targeted dropout makes the low-criticality experts almost free to remove and leaves the top experts essential: removing the 4 most critical costs 80%. Uniform dropout makes every expert about equally removable, at 9% to 13% for 4 experts whichever are chosen. Uniform dropout is the safer choice when experts must be removed without a ranking; when a ranking is available, targeted dropout is clearly better.

![Targeted against uniform dropout](assets/targeted_vs_uniform.png)

*Figure 3. Cost of removing 4 of 8 experts per layer under each ranking.*

### 6.5 Pruning without fine-tuning against pruning with it

| Model | Experts pruned | No fine-tune | 10M tokens | 20M tokens | 40M tokens |
|---|---|---|---|---|---|
| Standard MoE | 0 | 35.34 ± 0.20 | 36.15 ± 0.20 | 35.81 ± 0.18 | 35.01 ± 0.19 |
| Standard MoE | 2 | 44.34 ± 0.23 | 38.72 ± 0.26 | 37.86 ± 0.24 | 36.74 ± 0.24 |
| Standard MoE | 4 | 65.76 ± 1.41 | 42.90 ± 0.40 | 41.12 ± 0.35 | 39.49 ± 0.33 |
| AdaMoE | 0 | 35.84 ± 0.10 | 36.63 ± 0.11 | 36.29 ± 0.11 | 35.49 ± 0.10 |
| AdaMoE | 2 | 37.49 ± 0.22 | 37.77 ± 0.17 | 37.30 ± 0.18 | 36.41 ± 0.15 |
| AdaMoE | 4 | 42.12 ± 0.56 | 40.19 ± 0.29 | 39.35 ± 0.28 | 38.23 ± 0.23 |

*Table 5. Val PPL after pruning (mask mode, least-critical) and fine-tuning on fresh training tokens. AdaMoE is δ = 0.1.*

Each pruned checkpoint was fine-tuned for up to 40M tokens (about 10% of the training budget) with a fresh warmup (50 steps) to a learning rate of 1e-4 and cosine decay to 3e-5. The unpruned rows are a control: their perplexity first rises by about 2% at 10M tokens because of the learning-rate re-warm, then ends about 1% lower than before because the extra tokens are extra training.

- A pruned standard MoE catches up with AdaMoE pruned without fine-tuning after 20M to 40M tokens with 2 experts removed, and 10M to 20M tokens with 4 removed.
- With equal fine-tuning, AdaMoE stays ahead: 36.41 against 36.74 with 2 removed (p = 0.12) and 38.23 against 39.49 with 4 removed (p = 0.0075).
- AdaMoE trained with δ = 0.5 and pruned of 4 experts reaches 38.71 with no fine-tuning, lower than the standard MoE after 40M tokens (39.49, p = 0.053) and close to AdaMoE at δ = 0.1 after 40M tokens (38.23, p = 0.071). With 2 experts removed, fine-tuning still wins: the standard MoE after 40M tokens (36.74) beats AdaMoE at δ = 0.2 without fine-tuning (37.31, p = 0.033).

The fine-tuning runs evaluate pruned perplexity on 200 batches and the pruning curves on 100. On the checkpoints both measure, the unpruned values match exactly and the pruned values agree within 0.3%.

![Fine-tuning recovery](assets/finetune_recovery.png)

*Figure 4. Perplexity after pruning as a function of fine-tuning tokens. The dashed line is AdaMoE at δ = 0.5, pruned, without fine-tuning.*

### 6.6 Zero mode against mask mode

Zero mode, which leaves the router unchanged, is harsher than mask mode for every model: removing 2 experts costs 33.9% instead of 25.5% for the standard MoE and 7.2% instead of 4.7% for AdaMoE (Table 1). The ordering of the models is the same in both modes. The per-run zero-mode curves are in `results/reeval/`.

## 7. Analysis

### 7.1 Which experts to remove

| Model | Seeds | +% least-critical, 2 | +% least-used, 2 | +% random, 2 | +% most-critical, 2 |
|---|---|---|---|---|---|
| Standard MoE | 3 | 25.5 ± 0.9 | 40.5 ± 3.1 | 33.1 ± 0.8 | 39.9 ± 6.0 |
| AdaMoE, no dropout | 3 | 20.0 ± 2.3 | 20.0 ± 2.3 | 33.1 ± 2.3 | 50.8 ± 6.8 |
| AdaMoE, dropout 0.1 | 3 | 4.7 ± 0.3 | 5.0 ± 0.3 | 16.1 ± 3.7 | 38.5 ± 2.2 |
| Uniform dropout 0.1 | 3 | 8.0 ± 0.5 | 7.7 ± 0.3 | 10.8 ± 1.0 | 13.7 ± 1.4 |
| AdaMoE, dropout 0.5 | 3 | 0.1 ± 0.1 | 0.1 ± 0.1 | 11.7 ± 4.0 | 54.0 ± 13.7 |
| Uniform dropout 0.5 | 3 | 2.9 ± 0.2 | 2.8 ± 0.1 | 3.8 ± 0.5 | 4.8 ± 1.3 |

*Table 6. Percent perplexity increase with 2 of 8 experts removed per layer, by ranking (mask mode).*

In a standard MoE, criticality is a much better pruning ranking than usage: removing the 2 least-used experts costs 40.5%, worse than removing 2 at random (33.1%), while removing the 2 least-critical costs 25.5%. This suggests that rarely used experts in a standard MoE are not unimportant: per token, they can matter a great deal. In every model trained with the criticality-driven mechanisms, the least-used and least-critical rankings agree almost exactly. A plausible reason is that the mechanisms steer traffic away from low-criticality experts, so traffic and criticality come to rank experts the same way. Criticality therefore matters in two places: as a ranking for a model trained without it, and as the training signal that decides which experts become expendable.

### 7.2 How criticality evolves during training

![Criticality evolution](assets/criticality_evolution.png)

*Figure 5. Criticality of each expert in MoE layer 3 during training (seed 42). Rows are sorted by final criticality. The first 200 updates are fixed at 1 by the warmup.*

| Run (seed 42) | Last change, layer 2 | Last change, layer 3 | Last change, layer 4 | Last change, layer 5 | Overlap with final set at step 1000 |
|---|---|---|---|---|---|
| Standard MoE | 2650 | 610 | 850 | 1610 | 0.88 |
| AdaMoE, no dropout | 5850 | 5330 | 970 | 5850 | 0.88 |
| Uniform dropout 0.1 | 5850 | 5810 | 5570 | 5810 | 0.75 |
| AdaMoE, dropout 0.1 | 1170 | 1130 | 4730 | 2530 | 0.69 |
| AdaMoE, dropout 0.5 | 90 | 50 | 1010 | 290 | 0.94 |

*Table 7. Training step after which each layer's set of 4 least-critical experts never changes again (logs sampled every 40 steps).*

With strong targeted dropout the split into critical and expendable experts forms almost at once: at δ = 0.5 the 4 least-critical experts in each layer are fixed by step 1,010 at the latest, and by step 290 in three of the four layers, with near-zero criticality from then on (Figure 5, right). In the other runs the set still changes after step 1,000 in at least one layer, and under uniform dropout it keeps changing until the end of training. A plausible reading is a feedback loop: targeted dropout removes low-criticality experts more often, the model learns not to rely on them, and their criticality stays low. This is a single seed with logs sampled every 40 steps, so it is an observation rather than an established mechanism, but it suggests the pruning decision could be made well before training ends.

## 8. Discussion

**Limitations.**

- **Scale.** All runs use a 59.5M-parameter model with 8 experts per layer, trained on 387M tokens. Whether the effect holds for larger models, more experts or fine-grained experts is untested.
- **Perplexity only.** No downstream benchmarks were run; at this scale most of them sit near chance.
- **Memory, not compute.** Pruning experts reduces the parameters that must be stored (by 16% or 32% here) but not the compute per token, since every token still uses 2 experts.
- **Seeds.** The main comparisons use 3 seeds; δ = 0.05, δ = 0.3 and uniform dropout at δ = 0.2 use one. The p-values come from 3 seeds per side and should be read as indicative.
- **Untested alternative.** Dropout targeted by usage instead of criticality was not tested. Since the two rankings largely agree in models trained with these mechanisms, it may work similarly.
- **Unpruned cost.** Strong dropout costs unpruned quality: 1.4% at δ = 0.1 and 6.8% at δ = 0.5 relative to a standard MoE.

**Future work.** Scaling the study up, adding downstream evaluations, testing usage-targeted dropout, scheduling δ over training (for example strong early to fix the split, weaker later to recover unpruned quality), and measuring the actual memory and latency of the pruned models.

## 9. Conclusion

Training an MoE with expert dropout targeted by an online criticality estimate makes its least-critical experts removable without fine-tuning: removing 2 of 8 experts per layer costs 4.7% instead of 25.5%, and with stronger dropout (δ = 0.5) removing half of them costs 2.6%. The effect comes from the dropout alone, and specifically from its targeting: uniform dropout at the same rate is worse whenever experts are removed by a ranking. The dropout strength sets the trade-off between unpruned quality and how cheaply the model can be pruned, so it should be chosen for the amount of pruning planned.

## References

1. N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton, J. Dean. Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. ICLR 2017. arXiv:1701.06538.
2. D. Lepikhin, H. Lee, Y. Xu, D. Chen, O. Firat, Y. Huang, M. Krikun, N. Shazeer, Z. Chen. GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. ICLR 2021. arXiv:2006.16668.
3. W. Fedus, B. Zoph, N. Shazeer. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. JMLR 2022. arXiv:2101.03961.
4. Y. Zhou, T. Lei, H. Liu, N. Du, Y. Huang, V. Zhao, A. Dai, Z. Chen, Q. Le, J. Laudon. Mixture-of-Experts with Expert Choice Routing. NeurIPS 2022. arXiv:2202.09368.
5. D. Dai et al. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. ACL 2024. arXiv:2401.06066.
6. A. Fan, E. Grave, A. Joulin. Reducing Transformer Depth on Demand with Structured Dropout. ICLR 2020. arXiv:1909.11556.
7. X. Lu et al. Not All Experts are Equal: Efficient Expert Pruning and Skipping for Mixture-of-Experts Large Language Models. ACL 2024. arXiv:2402.14800.
8. Z. Su et al. Unveiling Super Experts in Mixture-of-Experts Large Language Models. ICLR 2026. arXiv:2507.23279.
9. T. Chen, S. Huang, Y. Xie, B. Jiao, D. Jiang, H. Zhou, J. Li, F. Wei. Task-Specific Expert Pruning for Sparse Mixture-of-Experts. arXiv:2206.00277, 2022.
10. N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, R. Salakhutdinov. Dropout: A Simple Way to Prevent Neural Networks from Overfitting. JMLR 2014.
11. J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, Y. Liu. RoFormer: Enhanced Transformer with Rotary Position Embedding. arXiv:2104.09864, 2021.
12. N. Shazeer. GLU Variants Improve Transformer. arXiv:2002.05202, 2020.
13. B. Zhang, R. Sennrich. Root Mean Square Layer Normalization. NeurIPS 2019. arXiv:1910.07467.

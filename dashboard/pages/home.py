"""
Home page: the result in thirty seconds, then a guide to the rest of the dashboard.
Every number is computed from results/ through the shared loader.
"""

import statistics
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from dashboard.components.charts import pruning_figure
from dashboard.components.data_loader import load_reeval_groups, pruned_pct, pruned_ppl

BASELINE, ADAMOE, STRONG, UNIFORM_STRONG = ("baseline", 0.0), ("full", 0.1), ("full", 0.5), ("uniform_drop", 0.5)


def mean_of(key, value):
    return statistics.mean(value(r) for r in groups[key])


st.title("🧠 AdaMoE")
st.markdown("#### Expert dropout targeted by criticality makes Mixture-of-Experts models prunable "
            "without fine-tuning")
st.markdown(
    "A Mixture-of-Experts model keeps every expert in memory even though each token uses only two. "
    "AdaMoE tracks how much the model relies on each expert while it trains, and drops the experts it "
    "relies on least more often. By the end of training those experts are known, and removing them "
    "costs very little, with no retraining.")

groups = load_reeval_groups()
needed = (BASELINE, ADAMOE, STRONG, UNIFORM_STRONG)
if not all(k in groups for k in needed):
    st.info("The headline results need the re-evaluation runs in results/reeval/.")
    st.stop()

cost2 = {k: mean_of(k, lambda r: pruned_pct(r, 2, "least_critical", "mask")) for k in (BASELINE, ADAMOE)}
half = mean_of(STRONG, lambda r: pruned_pct(r, 4, "least_critical", "mask"))
val = {k: mean_of(k, lambda r: r["val_perplexity"]) for k in (BASELINE, ADAMOE)}
half_ppl = {k: mean_of(k, lambda r: pruned_ppl(r, 4, "least_critical", "mask")) for k in (STRONG, UNIFORM_STRONG)}

tiles = [
    ("Removing 2 of 8 experts", f"+{cost2[ADAMOE]:.1f}%",
     f"perplexity increase for AdaMoE, against +{cost2[BASELINE]:.1f}% for a standard MoE"),
    ("Removing half the experts", f"+{half:.1f}%",
     "for AdaMoE trained with stronger dropout (δ = 0.5), with no fine-tuning"),
    ("Cost before any pruning", f"+{(val[ADAMOE] / val[BASELINE] - 1) * 100:.1f}%",
     f"unpruned perplexity, {val[ADAMOE]:.2f} against {val[BASELINE]:.2f} for a standard MoE"),
    ("Why targeting matters", f"{half_ppl[STRONG]:.2f}",
     (f"perplexity with half the experts removed, against {half_ppl[UNIFORM_STRONG]:.2f} for uniform "
      "dropout at the same rate")),
]
for col, (label, value, note) in zip(st.columns(4), tiles):
    with col.container(border=True):
        st.metric(label, value)
        st.caption(note)

st.plotly_chart(
    pruning_figure(groups, [BASELINE, ADAMOE, STRONG], "least_critical", "mask", True,
                   "Cost of removing the least-critical experts", height=400),
    use_container_width=True)
st.caption("Mask mode: removed experts leave the router and tokens re-route to the survivors. "
           "Mean ± std over 3 seeds per model, 387M training tokens each.")

st.markdown("### Explore")
overview, one_run = st.columns(2)
with overview.container(border=True):
    st.markdown("**Across all runs**")
    st.page_link("pages/results.py", label="Results", icon="🧪")
    st.caption("Every model and dropout strength, both pruning modes, four ways of choosing which experts "
               "to remove, and how much fine-tuning a standard MoE needs to catch up.")
with one_run.container(border=True):
    st.markdown("**Inside one training run**")
    st.page_link("pages/01_📈_Training.py", label="Routing Health", icon="📈")
    st.page_link("pages/02_🗺️_Expert_Map.py", label="Expert Map", icon="🗺️")
    st.page_link("pages/04_⭐_Super_Experts.py", label="Criticality", icon="⭐")
    st.page_link("pages/03_🔀_Routing.py", label="Token Routing", icon="🔀")
    st.caption("How the router balances load, which experts carry the traffic, and how each expert's "
               "criticality develops over training.")

with st.expander("How AdaMoE works"):
    st.markdown("""
- **Criticality.** For each expert, the model tracks `EMA(gradient norm) / EMA(utilization)`: how much
  the loss depends on the expert relative to how much traffic it handles. Scores are min-max normalized
  within each layer, so every layer has a least critical expert (0) and a most critical one (1).
- **Targeted expert dropout.** During training, expert *i* is dropped with probability
  `δ · (1 − criticality_i)`. The least critical expert is dropped with probability δ, the most critical
  never. The model learns not to depend on the experts it may lose.
- **Uniform dropout** (the control): every expert is dropped with the same probability, the layer mean
  of the targeted rates, so both drop the same expected number of experts at a given δ.
- **Pruning.** At evaluation the k least-critical experts are removed from every MoE layer.
- **Three other mechanisms** (a criticality bias on the router, adaptive capacity and a reweighted
  balance loss) were tested in ablations and did not change the cost of pruning. The targeted dropout
  accounts for the whole effect.
""")

with st.expander("Setup and caveats"):
    st.markdown("""
- **Model.** 32K vocabulary, 384 dimensions, 8 layers; layers 2 to 5 are MoE layers with 8 experts and
  top-2 routing. 59.5M parameters in total, 31.2M active per token.
- **Training.** 387M tokens of SlimPajama-6B per run, on Kaggle 4× L4. Main comparisons use 3 seeds.
- **Caveats.** One model scale, perplexity only, and removing experts saves memory but not compute per
  token, since every token still uses two experts.
""")

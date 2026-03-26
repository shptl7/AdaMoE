"""
Results page: the experiment findings with live controls.
Reads the re-evaluations and fine-tuning runs under results/ through the shared loader.
"""

import statistics
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from dashboard.components.charts import COLORS, GRAY, fmt, mean_std, pruning_figure
from dashboard.components.data_loader import (
    group_label,
    load_finetune_curves,
    load_reeval_groups,
    pruned_pct,
    pruned_ppl,
)

RANKINGS = {"least-critical": "least_critical", "least-used": "least_used",
            "random (5 draws)": "random", "most-critical": "most_critical"}
# Reading order for the picker and table: references, then each dropout family by δ, then ablations.
VARIANT_ORDER = ["baseline", "no_dropout", "full", "uniform_drop", "no_bias", "no_capacity", "no_loss"]
DEFAULT_GROUPS = [("baseline", 0.0), ("no_dropout", 0.0), ("uniform_drop", 0.1), ("full", 0.1)]
FT_BUDGETS = [0, 10, 20, 40]


def seeds_label(key, groups):
    n = len(groups[key])
    return f"{group_label(key)} ({n} seed{'s' if n > 1 else ''})"


st.title("🧪 Results")
st.markdown(
    "How much perplexity each model loses when experts are removed, and what changes it. "
    "Pick how experts are removed and which models to compare; every chart and the table "
    "below update together.")
st.caption("Mean ± std over seeds. Groups with one seed have no error bar. "
           "Source: the re-evaluation and fine-tuning runs in results/.")

groups = load_reeval_groups()
if not groups:
    st.info("No re-evaluation results found in results/reeval/.")
    st.stop()
ft = load_finetune_curves()
order = sorted(groups, key=lambda k: (VARIANT_ORDER.index(k[0]) if k[0] in VARIANT_ORDER
                                      else len(VARIANT_ORDER), k))

with st.container(border=True):
    c1, c2, c3 = st.columns([1, 1.2, 1])
    mode = c1.radio("Pruning mode", ["mask", "zero"], horizontal=True,
                    help="mask: pruned experts leave the router and tokens re-route to the survivors. "
                         "zero: the experts' weights are zeroed and the router is unchanged.")
    ranking_label = c2.selectbox("Which experts to remove", list(RANKINGS),
                                 help="The order in which experts are removed from every MoE layer.")
    ranking = RANKINGS[ranking_label]
    show_pct = c3.radio("Show", ["% increase", "perplexity"], horizontal=True,
                        help="% increase is relative to each run's own unpruned perplexity.") == "% increase"
    chosen = st.multiselect("Models to compare", order, default=[k for k in DEFAULT_GROUPS if k in groups],
                            format_func=lambda k: seeds_label(k, groups))

with st.expander("What the controls mean"):
    st.markdown("""
- **Mask mode** is how a pruned model would be deployed: removed experts leave the router, so tokens
  re-route to their best remaining experts. **Zero mode** leaves the router unchanged, so tokens still
  sent to a removed expert lose that share of their output. Zero mode is harsher.
- **Least-critical** removes the experts the model relies on least (the method's ranking).
  **Least-used** removes the ones that received the least traffic. **Random** averages 5 random draws.
  **Most-critical** removes the top experts first, as a stress test.
- **δ** is the expert dropout strength used in training: the least critical expert is dropped with
  probability δ, the most critical never. **Uniform dropout** drops every expert at the same average
  rate, as a control.
""")

st.plotly_chart(pruning_figure(groups, chosen, ranking, mode, show_pct, "Cost of removing experts"),
                use_container_width=True)
st.caption("Lower is better. Each line is one model averaged over its seeds; the x axis is how many of the "
           "8 experts are removed from every MoE layer.")

left, right = st.columns(2)

with left:
    k_sel = st.slider("Experts removed (trade-off chart)", 1, 4, 4)
    targeted = [k for k in [("no_dropout", 0.0)] + sorted(k for k in groups if k[0] == "full") if k in groups]
    uniform = sorted(k for k in groups if k[0] == "uniform_drop")
    fig2 = go.Figure()
    # Targeted labels go under their points (the curve arrives from the upper left), except δ=0,
    # whose steep segment runs straight down beneath it; uniform labels go above right.
    for keys, name, color, pos in ((targeted, "Targeted dropout", COLORS[("full", 0.1)],
                                    ["middle right" if k[1] == 0 else "bottom center" for k in targeted]),
                                   (uniform, "Uniform dropout", COLORS[("uniform_drop", 0.1)], "top right")):
        xs = [mean_std([r["val_perplexity"] for r in groups[k]]) for k in keys]
        ys = [mean_std([pruned_ppl(r, k_sel, ranking, mode) for r in groups[k]]) for k in keys]
        x_of = {k[1]: x for k, (x, _) in zip(keys, xs)}
        # δ=0.05 sits right next to δ=0.1 on the x axis, so its label would cover δ=0.1's.
        crowded = name.startswith("Targeted") and 0.05 in x_of and abs(x_of[0.05] - x_of.get(0.1, 99)) < 0.3
        text = ["" if crowded and k[1] == 0.05 else f"δ={k[1]:g}" for k in keys]
        fig2.add_trace(go.Scatter(
            x=[m for m, _ in xs], y=[m for m, _ in ys], name=name, mode="lines+markers+text",
            text=text, textposition=pos, line={"color": color, "width": 2},
            hovertext=[f"{name}, δ={k[1]:g}" for k in keys],
            error_x={"type": "data", "array": [s for _, s in xs], "visible": True},
            error_y={"type": "data", "array": [s for _, s in ys], "visible": True}))
    fig2.update_layout(title=f"Dropout strength: unpruned vs {k_sel} removed", height=420,
                       xaxis_title="Unpruned val perplexity", yaxis_title=f"Val perplexity, {k_sel} removed",
                       legend={"orientation": "h", "y": -0.25}, margin={"t": 50})
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Each point is one dropout strength δ. Moving right costs unpruned quality; moving down makes "
               "the pruned model better. δ=0 is AdaMoE without dropout.")

with right:
    k_ft = st.radio("Experts removed (fine-tuning chart)", [2, 4], horizontal=True, index=1)
    if not ft:
        st.info("Fine-tuning results not found in results/finetune/.")
    else:
        fig3 = go.Figure()
        for key in (("baseline", 0.0), ("full", 0.1)):
            stats = [mean_std(ft[(key[0], k_ft)][b]) for b in FT_BUDGETS]
            fig3.add_trace(go.Scatter(x=FT_BUDGETS, y=[m for m, _ in stats], mode="lines+markers",
                                      name=group_label(key), line={"color": COLORS[key], "width": 2},
                                      error_y={"type": "data", "array": [s for _, s in stats], "visible": True}))
        if ("full", 0.5) in groups:
            ref = statistics.mean(pruned_ppl(r, k_ft, "least_critical", "mask") for r in groups[("full", 0.5)])
            fig3.add_trace(go.Scatter(x=[0, 40], y=[ref, ref], mode="lines", name="AdaMoE, δ=0.5, no fine-tuning",
                                      line={"color": GRAY, "dash": "dash", "width": 1.5}))
        fig3.update_layout(title=f"Fine-tuning after removing {k_ft} experts", height=420,
                           xaxis={"title": "Fine-tuning tokens (millions)", "tickvals": FT_BUDGETS},
                           yaxis_title="Val perplexity", legend={"orientation": "h", "y": -0.25},
                           margin={"t": 50})
        st.plotly_chart(fig3, use_container_width=True)
        st.caption("Each pruned model is fine-tuned on fresh tokens (40M is about 10% of the training budget). "
                   "Always mask mode and least-critical removal, whatever the controls above say.")

rows = [{"Model": group_label(key), "Seeds": len(groups[key]),
         "Val PPL": fmt([r["val_perplexity"] for r in groups[key]], 2),
         "+% 2 removed": fmt([pruned_pct(r, 2, ranking, mode) for r in groups[key]]),
         "+% 4 removed": fmt([pruned_pct(r, 4, ranking, mode) for r in groups[key]]),
         "PPL 4 removed": fmt([pruned_ppl(r, 4, ranking, mode) for r in groups[key]], 2)}
        for key in order]
st.markdown(f"#### All models ({mode} mode, {ranking_label} first)")
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
st.caption("Val PPL is unpruned. The three ablations at the bottom each switch off one mechanism other than "
           "dropout; they barely change the cost of pruning.")

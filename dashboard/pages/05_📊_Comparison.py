"""
Page 5: Model Comparison & Ablation Results
=============================================
Side-by-side comparison of all model variants.
Produces the tables that go directly into the paper.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from dashboard.components.data_loader import load_eval_results, run_selector

st.set_page_config(page_title="Comparison | AdaMoE", page_icon="📊", layout="wide")
st.title("📊 Model Comparison & Ablation Study")

results = load_eval_results()

if not results:
    st.warning("No evaluation results found. Run evaluations first.")
    st.code("bash scripts/run_full_eval.sh", language="bash")
    st.stop()

st.success(f"Loaded results for {len(results)} models.")

# =============================================================================
# Section 1: Main Comparison Table
# =============================================================================

st.markdown("## Main Results")
st.caption("Dense vs Standard MoE vs AdaMoE — all trained on 10B tokens from SlimPajama.")

main_models = []
for key in ["dense_baseline", "moe_baseline", "adamoe_full"]:
    if key in results:
        r = results[key]
        main_models.append({
            "Model": key.replace("_", " ").title(),
            "Total Params": f"{r.get('total_params_m', 0):.0f}M",
            "Active Params": f"{r.get('active_params_m', 0):.0f}M",
            "Val PPL ↓": r.get("val_perplexity", 0),
            **{t.replace("_", " ").title(): r.get("downstream", {}).get(t, 0)
               for t in ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande"]},
            "Avg ↑": r.get("downstream_avg", 0),
        })

if main_models:
    df = pd.DataFrame(main_models)
    
    # Style the dataframe
    st.dataframe(
        df.style.highlight_min(subset=["Val PPL ↓"], color="#d4edda")
                .highlight_max(subset=["Avg ↑"], color="#d4edda")
                .format(precision=1),
        use_container_width=True,
        hide_index=True,
    )
    
    # Bar chart comparison
    if any(r.get("downstream") for r in results.values()):
        st.markdown("### Downstream Task Performance")
        
        tasks = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande"]
        fig = go.Figure()
        
        bar_colors = {"dense_baseline": "#90a4ae", "moe_baseline": "#667eea", "adamoe_full": "#f5576c"}
        
        for key in ["dense_baseline", "moe_baseline", "adamoe_full"]:
            if key not in results:
                continue
            ds = results[key].get("downstream", {})
            if not ds:
                continue
            
            fig.add_trace(go.Bar(
                name=key.replace("_", " ").title(),
                x=[t.replace("_", " ").title() for t in tasks],
                y=[ds.get(t, 0) for t in tasks],
                marker_color=bar_colors.get(key, "gray"),
            ))
        
        fig.update_layout(
            barmode="group",
            height=400,
            template="plotly_white",
            yaxis_title="Accuracy (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# Section 2: Ablation Study
# =============================================================================

st.markdown("---")
st.markdown("## Ablation Study")
st.caption("Each row adds one AdaMoE component. Shows the contribution of each feature.")

ablation_order = [
    ("adamoe_baseline", "Standard MoE", "✗", "✗", "✗", "✗"),
    ("adamoe_crit_only", "+ Criticality Est.", "✗", "✗", "✗", "✗"),
    ("adamoe_no_bias", "- Crit Bias", "✗", "✓", "✓", "✓"),
    ("adamoe_no_capacity", "- Adapt Cap", "✓", "✗", "✓", "✓"),
    ("adamoe_no_loss", "- Mod Loss", "✓", "✓", "✗", "✓"),
    ("adamoe_no_dropout", "- Expert Drop", "✓", "✓", "✓", "✗"),
    ("adamoe_full", "Full AdaMoE", "✓", "✓", "✓", "✓"),
    ("adamoe_uniform_drop", "Uniform Drop", "✓", "✓", "✓", "uniform"),
]

# Also check for ablation_ prefix naming, and for seeded runs (the table shows seed 42)
def find_result(key):
    for k in (key, f"{key}_s42", f"ablation_{key.replace('adamoe_', '')}"):
        if k in results:
            return results[k]
    return None

ablation_rows = []
for key, name, bias, cap, loss, drop in ablation_order:
    r = find_result(key)
    if r is None:
        continue
    
    ablation_rows.append({
        "Variant": name,
        "Crit Bias": bias,
        "Adapt Cap": cap,
        "Mod Loss": loss,
        "Expert Drop": drop,
        "Val PPL ↓": r.get("val_perplexity", 0),
        "Prune-2 Deg% ↓": r.get("prune_degradation_at_2", 0),
        "Super Experts": r.get("num_super_experts", 0),
    })

if ablation_rows:
    abl_df = pd.DataFrame(ablation_rows)
    
    st.dataframe(
        abl_df.style.highlight_min(subset=["Val PPL ↓", "Prune-2 Deg% ↓"], color="#d4edda")
                    .format({"Val PPL ↓": "{:.1f}", "Prune-2 Deg% ↓": "{:.1f}%"}, precision=1),
        use_container_width=True,
        hide_index=True,
    )
    
    # Visual: PPL and Pruning side by side
    col1, col2 = st.columns(2)
    
    with col1:
        fig = go.Figure(data=go.Bar(
            x=[r["Variant"] for r in ablation_rows],
            y=[r["Val PPL ↓"] for r in ablation_rows],
            marker_color=["#f5576c" if "Full" in r["Variant"] else "#667eea" 
                         for r in ablation_rows],
        ))
        fig.update_layout(
            height=350, template="plotly_white",
            title="Validation Perplexity by Variant",
            yaxis_title="Perplexity (lower is better)",
            xaxis_tickangle=45,
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = go.Figure(data=go.Bar(
            x=[r["Variant"] for r in ablation_rows],
            y=[r["Prune-2 Deg% ↓"] for r in ablation_rows],
            marker_color=["#f5576c" if "Full" in r["Variant"] else "#ffa726" 
                         for r in ablation_rows],
        ))
        fig.update_layout(
            height=350, template="plotly_white",
            title="Pruning Degradation (2 experts removed)",
            yaxis_title="% PPL Increase (lower is better)",
            xaxis_tickangle=45,
        )
        st.plotly_chart(fig, use_container_width=True)

else:
    st.info("No ablation results found. Run ablations:\n\n"
            "```\npython scripts/run_ablations.py\n```")

# =============================================================================
# Section 3: Efficiency Analysis
# =============================================================================

st.markdown("---")
st.markdown("## Efficiency Analysis")
st.caption("Parameter efficiency: quality per compute dollar.")

efficiency_data = []
for name, r in results.items():
    ppl = r.get("val_perplexity", 0)
    active = r.get("active_params_m", 0)
    total = r.get("total_params_m", 0)
    
    if ppl > 0 and active > 0:
        efficiency_data.append({
            "model": name.replace("_", " ").title(),
            "active_params": active,
            "total_params": total,
            "perplexity": ppl,
            "capacity_ratio": total / active if active > 0 else 1,
        })

if efficiency_data:
    eff_df = pd.DataFrame(efficiency_data)
    
    fig = px.scatter(
        eff_df,
        x="active_params",
        y="perplexity",
        size="total_params",
        color="model",
        hover_data=["total_params", "capacity_ratio"],
        labels={
            "active_params": "Active Parameters (M)",
            "perplexity": "Validation Perplexity",
            "total_params": "Total Parameters (M)",
        },
    )
    fig.update_layout(
        height=450,
        template="plotly_white",
        title="Perplexity vs Active Parameters (bubble size = total params)",
    )
    st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# Section 4: Raw Results JSON
# =============================================================================

with st.expander("📋 Raw Results (JSON)"):
    st.json(results)

# =============================================================================
# Section 5: Export for Paper
# =============================================================================

st.markdown("---")
st.markdown("## Export for Paper")

col1, col2 = st.columns(2)

with col1:
    latex_path = Path("tables/main_table.tex")
    if latex_path.exists():
        st.download_button(
            "📥 Download Main Table (LaTeX)",
            latex_path.read_text(),
            file_name="main_table.tex",
            mime="text/plain",
        )
    else:
        st.info("Generate tables first:\n```\npython -m src.evaluation.results_aggregator\n```")

with col2:
    latex_path = Path("tables/ablation_table.tex")
    if latex_path.exists():
        st.download_button(
            "📥 Download Ablation Table (LaTeX)",
            latex_path.read_text(),
            file_name="ablation_table.tex",
            mime="text/plain",
        )

# JSON export for everything
json_str = json.dumps(results, indent=2)
st.download_button(
    "📥 Download All Results (JSON)",
    json_str,
    file_name="adamoe_results.json",
    mime="application/json",
)

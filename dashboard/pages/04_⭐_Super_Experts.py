"""
Page 4: Super Expert Analysis
================================
The heart of the AdaMoE story. Shows:
- How criticality scores evolve over training
- When super experts emerge
- What makes a super expert "super"
- Pruning robustness comparison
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
from dashboard.components.data_loader import (
    run_selector, load_criticality_logs, load_eval_results, load_analysis,
)

st.set_page_config(page_title="Super Experts | AdaMoE", page_icon="⭐", layout="wide")
st.title("⭐ Super Expert Analysis")
st.caption("Understanding which experts are critical and why.")

# =============================================================================
# Data Loading
# =============================================================================

run_name = run_selector(key="super_run")
if not run_name:
    st.stop()

crit_df = load_criticality_logs(run_name)
eval_results = load_eval_results()
analysis = load_analysis()

if crit_df is None:
    st.warning("No criticality logs found. Train with AdaMoE to generate these.")
    st.info("```\npython scripts/train_adamoe.py --variant full\n```")
    st.stop()

# =============================================================================
# Section 1: Criticality Evolution Over Training
# =============================================================================

st.markdown("## Criticality Score Evolution")
st.caption("Watch how expert importance emerges and stabilizes over training. Super experts typically emerge in the first 20% of training.")

layers = sorted(crit_df["layer"].unique())
selected_layer = st.selectbox("Select layer", layers,
                               format_func=lambda x: f"Layer {x}",
                               key="crit_layer")

layer_df = crit_df[crit_df["layer"] == selected_layer]
experts = sorted(layer_df["expert"].unique())
colors = px.colors.qualitative.Set1

fig = go.Figure()

for e in experts:
    expert_df = layer_df[layer_df["expert"] == e].sort_values("step")
    
    # Check if this expert is ever super
    ever_super = expert_df["is_super"].any()
    
    fig.add_trace(go.Scatter(
        x=expert_df["step"],
        y=expert_df["criticality"],
        mode="lines",
        name=f"Expert {e}" + (" ⭐" if ever_super else ""),
        line=dict(
            color=colors[e % len(colors)],
            width=3 if ever_super else 1.5,
            dash=None if ever_super else "dot",
        ),
        opacity=1.0 if ever_super else 0.5,
    ))

fig.update_layout(
    height=450,
    template="plotly_white",
    xaxis_title="Training Step",
    yaxis_title="Criticality Score",
    title=f"Layer {selected_layer}: Expert Criticality Over Training",
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)

st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# Section 2: Super Expert Snapshot (Latest Step)
# =============================================================================

st.markdown("---")
st.markdown("## Current Super Expert Map")

latest_step = crit_df["step"].max()
latest_df = crit_df[crit_df["step"] == latest_step]

if len(latest_df) > 0:
    # Build a card grid
    for layer in layers:
        layer_data = latest_df[latest_df["layer"] == layer].sort_values("expert")
        
        if len(layer_data) == 0:
            continue
        
        st.markdown(f"#### Layer {layer}")
        
        cols = st.columns(len(layer_data))
        for i, (_, row) in enumerate(layer_data.iterrows()):
            with cols[i]:
                is_super = row["is_super"]
                crit_val = row["criticality"]
                grad_val = row["grad_norm"]
                
                # Visual indicator
                if is_super:
                    st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #f093fb, #f5576c); 
                                border-radius: 12px; padding: 15px; text-align: center; color: white;">
                        <div style="font-size: 12px; opacity: 0.8;">Expert {int(row['expert'])}</div>
                        <div style="font-size: 24px; font-weight: bold;">⭐ {crit_val:.2f}</div>
                        <div style="font-size: 10px;">SUPER EXPERT</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="background: #f0f2f6; border-radius: 12px; 
                                padding: 15px; text-align: center;">
                        <div style="font-size: 12px; opacity: 0.6;">Expert {int(row['expert'])}</div>
                        <div style="font-size: 24px; font-weight: bold;">{crit_val:.2f}</div>
                        <div style="font-size: 10px; opacity: 0.5;">Normal</div>
                    </div>
                    """, unsafe_allow_html=True)
        
        st.markdown("")  # spacer

# =============================================================================
# Section 3: What Makes Super Experts Special?
# =============================================================================

st.markdown("---")
st.markdown("## What Makes Super Experts Special?")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Gradient Magnitude vs Utilization")
    st.caption("Super experts have high gradient impact relative to their traffic share.")
    
    if len(latest_df) > 0:
        fig = px.scatter(
            latest_df,
            x="grad_norm",
            y="criticality",
            color="is_super",
            size="criticality",
            hover_data=["layer", "expert"],
            color_discrete_map={True: "#f5576c", False: "#667eea"},
            labels={
                "grad_norm": "Gradient Magnitude (EMA)",
                "criticality": "Criticality Score",
                "is_super": "Super Expert",
            },
        )
        fig.update_layout(height=400, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### Criticality Distribution")
    st.caption("The distribution should be skewed right — most experts are normal, a few are critical.")
    
    if len(latest_df) > 0:
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=latest_df["criticality"],
            nbinsx=20,
            name="All Experts",
            marker_color="#667eea",
            opacity=0.7,
        ))
        
        super_df = latest_df[latest_df["is_super"]]
        if len(super_df) > 0:
            fig.add_trace(go.Histogram(
                x=super_df["criticality"],
                nbinsx=20,
                name="Super Experts",
                marker_color="#f5576c",
                opacity=0.8,
            ))
        
        fig.update_layout(
            height=400,
            template="plotly_white",
            barmode="overlay",
            xaxis_title="Criticality Score",
            yaxis_title="Count",
        )
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# Section 4: Adaptive Capacity Visualization
# =============================================================================

if "capacity" in latest_df.columns and latest_df["capacity"].sum() > 0:
    st.markdown("---")
    st.markdown("## Adaptive Capacity Allocation")
    st.caption("Critical experts receive more token capacity. This is the adaptive mechanism in action.")
    
    sel_layer = st.selectbox("Layer", layers, key="cap_layer",
                              format_func=lambda x: f"Layer {x}")
    
    layer_cap = latest_df[latest_df["layer"] == sel_layer].sort_values("expert")
    
    if len(layer_cap) > 0:
        fig = go.Figure()
        
        is_super_list = layer_cap["is_super"].tolist()
        bar_colors = ["#f5576c" if s else "#667eea" for s in is_super_list]
        
        fig.add_trace(go.Bar(
            x=[f"Expert {int(e)}" for e in layer_cap["expert"]],
            y=layer_cap["capacity"],
            marker_color=bar_colors,
            text=[f"{'⭐' if s else ''}" for s in is_super_list],
            textposition="outside",
        ))
        
        # Uniform capacity reference
        avg_cap = layer_cap["capacity"].mean()
        fig.add_hline(y=avg_cap, line_dash="dash", line_color="gray",
                      annotation_text="Uniform baseline")
        
        fig.update_layout(
            height=350,
            template="plotly_white",
            yaxis_title="Token Capacity",
            title=f"Layer {sel_layer}: Per-Expert Capacity Allocation",
        )
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# Section 5: Pruning Robustness
# =============================================================================

st.markdown("---")
st.markdown("## Pruning Robustness Comparison")
st.caption("The key result: AdaMoE degrades more gracefully when experts are removed.")

# Load pruning data from eval results
prune_data = {}
for name, data in eval_results.items():
    if "prune_perplexities" in data and data["prune_perplexities"]:
        prune_data[name] = data["prune_perplexities"]

if prune_data:
    fig = go.Figure()
    line_styles = {"adamoe_full": dict(color="#f5576c", width=3),
                   "moe_baseline": dict(color="#667eea", width=3),
                   "adamoe_no_dropout": dict(color="#ffa726", width=2, dash="dash"),
                   "adamoe_baseline": dict(color="#90a4ae", width=2, dash="dot")}
    
    for model_name, ppls in prune_data.items():
        x_vals = sorted(int(k) for k in ppls.keys())
        y_vals = [ppls[str(k)] if str(k) in ppls else ppls.get(k) for k in x_vals]
        
        style = line_styles.get(model_name, dict(color="gray", width=1))
        
        display_name = model_name.replace("_", " ").title()
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="lines+markers",
            name=display_name,
            line=style,
            marker=dict(size=8),
        ))
    
    fig.update_layout(
        height=450,
        template="plotly_white",
        xaxis_title="Number of Experts Pruned (per layer)",
        yaxis_title="Validation Perplexity",
        title="Pruning Robustness: Perplexity vs. Experts Removed",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.info("""
    **Key insight:** AdaMoE (full) shows the smallest perplexity increase 
    when experts are pruned, because expert dropout during training forced 
    the model to develop redundancy among non-critical experts.
    """)
else:
    st.info("Run evaluation with pruning to see this chart:\n\n"
            "```\npython scripts/evaluate.py --checkpoint path/to/ckpt\n```")

"""
Page: Criticality
=================
How each expert's criticality develops over one training run, which experts are
flagged as super experts, and how adaptive capacity follows criticality.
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
    run_selector, load_criticality_logs, load_analysis,
)

st.title("⭐ Criticality")
st.markdown("Which experts the model relies on, and how that develops over one training run. "
            "Criticality is `EMA(gradient norm) / EMA(utilization)`, min-max normalized within each "
            "layer; it decides which experts targeted dropout drops and which pruning removes.")

# =============================================================================
# Data Loading
# =============================================================================

run_name = run_selector(key="super_run")
if not run_name:
    st.stop()

crit_df = load_criticality_logs(run_name)
analysis = load_analysis()

if crit_df is None:
    st.info(f"`{run_name}` has no criticality logs. Pick another run.")
    st.stop()

# =============================================================================
# Section 1: Criticality Evolution Over Training
# =============================================================================

st.markdown("## Criticality over training")
st.caption("One line per expert in the chosen layer. Scores are fixed at 1 for the first 200 updates "
           "(warmup). With strong targeted dropout the low-criticality experts separate early and stay "
           "low; compare AdaMoE at δ=0.5 with uniform dropout.")

layers = sorted(crit_df["layer"].unique())
selected_layer = st.selectbox("Select layer", layers,
                               format_func=lambda x: f"Layer {x}",
                               key="crit_layer")

layer_df = crit_df[crit_df["layer"] == selected_layer]
experts = sorted(layer_df["expert"].unique())
# Eight distinguishable hues, none as pale as Set1's yellow on a white background.
colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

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
    xaxis_title="Training step",
    yaxis_title="Criticality",
    title=f"Layer {selected_layer}: criticality per expert (⭐ flagged as a super expert at some step)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)

st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# Section 2: Super Expert Snapshot (Latest Step)
# =============================================================================

st.markdown("---")
st.markdown("## Super experts at the last logged step")

latest_step = crit_df["step"].max()
st.caption(f"Each card is one expert's criticality at step {latest_step}. ⭐ marks experts flagged as super "
           "experts: more than 1.5 standard deviations above their layer's mean.")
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
                    <div style="background: #6250d6;
                                border-radius: 12px; padding: 15px; text-align: center; color: white;">
                        <div style="font-size: 12px; opacity: 0.8;">Expert {int(row['expert'])} ⭐</div>
                        <div style="font-size: 24px; font-weight: bold;">{crit_val:.2f}</div>
                        <div style="font-size: 10px;">Super expert</div>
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
st.markdown("## What sets critical experts apart")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Gradient norm vs criticality")
    st.caption("Each dot is one expert at the last logged step. Criticality also divides by traffic, so "
               "experts with similar gradients can score very differently.")
    
    if len(latest_df) > 0:
        fig = px.scatter(
            latest_df,
            x="grad_norm",
            y="criticality",
            color="is_super",
            size="criticality",
            hover_data=["layer", "expert"],
            color_discrete_map={True: "#6250d6", False: "#2a78d6"},
            labels={
                "grad_norm": "Gradient norm",
                "criticality": "Criticality",
                "is_super": "Super expert",
            },
        )
        fig.update_layout(height=400, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("### Criticality distribution")
    st.caption("Scores of all experts at the last logged step. Each layer contributes one 0 and one 1 by "
               "construction.")

    if len(latest_df) > 0:
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=latest_df["criticality"],
            nbinsx=20,
            name="All experts",
            marker_color="#2a78d6",
            opacity=0.7,
        ))

        super_df = latest_df[latest_df["is_super"]]
        if len(super_df) > 0:
            fig.add_trace(go.Histogram(
                x=super_df["criticality"],
                nbinsx=20,
                name="Super experts",
                marker_color="#6250d6",
                opacity=0.8,
            ))

        fig.update_layout(
            height=400,
            template="plotly_white",
            barmode="overlay",
            xaxis_title="Criticality",
            yaxis_title="Experts",
        )
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# Section 4: Adaptive Capacity Visualization
# =============================================================================

if "capacity" in latest_df.columns and latest_df["capacity"].sum() > 0:
    st.markdown("---")
    st.markdown("## Adaptive capacity")
    st.caption("Token slots per expert at the last logged step: capacity = C · (N·k/E) · (1 + 0.3 · "
               "criticality). Runs trained without adaptive capacity show equal bars. Ablations found this "
               "mechanism does not change the cost of pruning.")
    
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
st.info("Pruning results across all runs, in both pruning modes, are on the **Results** page.")

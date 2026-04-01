"""
Page: Routing Health
====================
How the router behaves over one training run: balance loss, entropy, load spread,
dropped tokens, and how many experts are flagged as super experts.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from dashboard.components.data_loader import (
    run_selector, load_routing_logs, load_criticality_logs, load_training_metrics,
)

st.title("📈 Routing Health")
st.markdown("How the router behaves over one training run: whether load stays balanced, how spread out "
            "the routing is, and how many tokens overflow an expert's capacity. Pick a run below.")

# ── Run selector ────────────────────────────────────────────
run_name = run_selector(key="training_run")
if not run_name:
    st.stop()

# ── Load data ───────────────────────────────────────────────
routing_df = load_routing_logs(run_name)
crit_df = load_criticality_logs(run_name)
metrics_df = load_training_metrics(run_name)

if routing_df is None and metrics_df is None:
    st.info(f"`{run_name}` has no routing logs. Pick another run; runs trained with "
            "`scripts/train_adamoe.py` write them to `logs/<run>/`.")
    st.stop()

# =============================================================================
# Row 1: Key Metrics Over Time
# =============================================================================

if metrics_df is not None and len(metrics_df) > 0:
    st.markdown("### Router health over training")
    st.caption("At each logged step: the balance loss of the first MoE layer, router entropy averaged over "
               "the MoE layers, the spread (std) of expert loads across all MoE layers, and tokens dropped "
               "in all MoE layers because their chosen expert was full. Falling balance loss and load "
               "spread mean traffic is evening out across experts.")
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Balance loss (first MoE layer)", "Router entropy (mean)",
                        "Load spread (std)", "Tokens dropped"),
        vertical_spacing=0.22,
        horizontal_spacing=0.08,
    )
    
    if "aux_loss" in metrics_df.columns:
        fig.add_trace(
            go.Scatter(x=metrics_df["step"], y=metrics_df["aux_loss"],
                      mode="lines", name="Aux Loss",
                      line=dict(color="#667eea", width=2)),
            row=1, col=1,
        )
    
    if "avg_entropy" in metrics_df.columns:
        fig.add_trace(
            go.Scatter(x=metrics_df["step"], y=metrics_df["avg_entropy"],
                      mode="lines", name="Avg Entropy",
                      line=dict(color="#f5576c", width=2)),
            row=1, col=2,
        )
    
    if "load_std" in metrics_df.columns:
        fig.add_trace(
            go.Scatter(x=metrics_df["step"], y=metrics_df["load_std"],
                      mode="lines", name="Load Std",
                      line=dict(color="#0cce6b", width=2)),
            row=2, col=1,
        )
    
    if "total_dropped" in metrics_df.columns:
        fig.add_trace(
            go.Scatter(x=metrics_df["step"], y=metrics_df["total_dropped"],
                      mode="lines", name="Dropped",
                      line=dict(color="#ffa726", width=2)),
            row=2, col=2,
        )
    
    fig.update_layout(height=500, showlegend=False, template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# Row 2: Per-Layer Entropy Over Time
# =============================================================================

if routing_df is not None and len(routing_df) > 0:
    st.markdown("### Router entropy per MoE layer")
    st.caption("Entropy of each layer's routing probabilities, in nats. The maximum, ln 8 ≈ 2.08, means a "
               "token is spread evenly over all 8 experts; lower values mean the router picks experts with "
               "more confidence.")
    
    # Get unique layers and subsample steps for performance
    layers = sorted(routing_df["layer"].unique())
    entropy_by_layer = routing_df.groupby(["step", "layer"])["entropy"].first().reset_index()
    
    fig = go.Figure()
    colors = px.colors.qualitative.Set2
    
    for i, layer in enumerate(layers):
        layer_data = entropy_by_layer[entropy_by_layer["layer"] == layer]
        fig.add_trace(go.Scatter(
            x=layer_data["step"],
            y=layer_data["entropy"],
            mode="lines",
            name=f"Layer {layer}",
            line=dict(color=colors[i % len(colors)], width=2),
            opacity=0.85,
        ))
    
    fig.update_layout(
        height=400,
        template="plotly_white",
        xaxis_title="Training Step",
        yaxis_title="Router Entropy",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# Row 3: Load Distribution Animation
# =============================================================================

if routing_df is not None and len(routing_df) > 0:
    st.markdown("### Expert load at one step")
    st.caption("Fraction of tokens that picked each expert as one of their two experts, so each layer's "
               "bars add up to 2. The dashed line is perfectly even routing. Drag the slider to move "
               "through training.")

    steps = sorted(routing_df["step"].unique())
    selected_step = st.select_slider("Training step", options=steps, value=steps[-1],
                                     key="load_step_slider")

    step_data = routing_df[routing_df["step"] == selected_step]
    step_data = step_data.assign(layer=step_data["layer"].map(lambda l: f"Layer {l}"))
    
    if len(step_data) > 0:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Grouped bar chart: layers × experts
            fig = px.bar(
                step_data,
                x="expert",
                y="load",
                color="layer",
                barmode="group",
                title=f"Expert load at step {selected_step}",
                labels={"expert": "Expert", "load": "Fraction of tokens", "layer": "MoE layer"},
            )
            fig.update_layout(height=400, template="plotly_white")

            # Each token picks top-k experts, so loads sum to k per layer and even routing is k / E.
            num_experts = step_data["expert"].nunique()
            even = step_data.groupby("layer")["load"].sum().mean() / num_experts
            fig.add_hline(y=even, line_dash="dash", line_color="#52514e", opacity=0.7,
                          annotation_text=f"Even routing ({even:.2f})")
            
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Summary stats for this step
            st.markdown(f"**Step {selected_step}**")
            
            avg_entropy = step_data.groupby("layer")["entropy"].first().mean()
            max_load = step_data["load"].max()
            min_load = step_data["load"].min()
            total_drop = step_data.groupby("layer")["dropped"].first().sum()
            
            st.metric("Avg Entropy", f"{avg_entropy:.3f}")
            st.metric("Max Expert Load", f"{max_load:.3f}")
            st.metric("Min Expert Load", f"{min_load:.3f}")
            st.metric("Load Imbalance", f"{max_load/max(min_load, 1e-6):.1f}x")
            st.metric("Tokens Dropped", f"{int(total_drop)}")

# =============================================================================
# Row 4: Criticality Emergence 
# =============================================================================

if crit_df is not None and len(crit_df) > 0:
    st.markdown("---")
    st.markdown("### Experts flagged as super experts")
    st.caption("An expert is flagged when its criticality is more than 1.5 standard deviations above its "
               "layer's mean. The count is summed over the 4 MoE layers.")
    
    super_counts = crit_df.groupby("step")["is_super"].sum().reset_index()
    super_counts.columns = ["step", "num_super"]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=super_counts["step"],
        y=super_counts["num_super"],
        mode="lines+markers",
        name="Super Experts",
        line=dict(color="#f5576c", width=3),
        marker=dict(size=4),
    ))
    fig.update_layout(
        height=300,
        template="plotly_white",
        xaxis_title="Training Step",
        yaxis_title="Number of Super Experts",
    )
    st.plotly_chart(fig, use_container_width=True)

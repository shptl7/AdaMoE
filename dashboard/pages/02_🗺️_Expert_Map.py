"""
Page: Expert Map
================
Which experts carry the traffic in each MoE layer, and how critical each one is,
at any logged step of one training run.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from dashboard.components.data_loader import (
    run_selector, load_routing_logs, load_criticality_logs, load_analysis,
)
st.title("🗺️ Expert Map")
st.markdown("Every expert in every MoE layer at one moment of training: how much traffic it gets and "
            "how critical it is. The step slider applies to both maps.")

run_name = run_selector(key="map_run")
if not run_name:
    st.stop()

routing_df = load_routing_logs(run_name)
crit_df = load_criticality_logs(run_name)

if routing_df is None:
    st.info(f"`{run_name}` has no routing logs. Pick another run.")
    st.stop()

# =============================================================================
# Main Heatmap: Layers × Experts
# =============================================================================

steps = sorted(routing_df["step"].unique())
selected_step = st.select_slider("Training step", options=steps, value=steps[-1], key="heatmap_step")

st.markdown("### Expert load")
st.caption("Rows are MoE layers and columns are experts. Color is the fraction of tokens that picked the "
           "expert as one of their two, so a perfectly even layer reads 0.25 everywhere. "
           "⭐ marks experts flagged as super experts at this step.")

step_data = routing_df[routing_df["step"] == selected_step]

if len(step_data) > 0:
    layers = sorted(step_data["layer"].unique())
    experts = sorted(step_data["expert"].unique())
    
    # Build heatmap matrix
    heat_matrix = np.zeros((len(layers), len(experts)))
    for i, layer in enumerate(layers):
        for j, expert in enumerate(experts):
            mask = (step_data["layer"] == layer) & (step_data["expert"] == expert)
            vals = step_data.loc[mask, "load"]
            if len(vals) > 0:
                heat_matrix[i, j] = vals.iloc[0]
    
    # Super expert overlay
    super_annotations = []
    if crit_df is not None:
        crit_step = crit_df[crit_df["step"] == selected_step]
        for i, layer in enumerate(layers):
            for j, expert in enumerate(experts):
                mask = (crit_step["layer"] == layer) & (crit_step["expert"] == expert)
                is_super = crit_step.loc[mask, "is_super"]
                if len(is_super) > 0 and is_super.iloc[0]:
                    super_annotations.append(
                        dict(x=j, y=i, text="⭐", showarrow=False,
                             font=dict(size=16))
                    )
    
    fig = go.Figure(data=go.Heatmap(
        z=heat_matrix,
        x=[f"Expert {e}" for e in experts],
        y=[f"Layer {l}" for l in layers],
        colorscale="Purples",
        colorbar=dict(title="Load"),
        hovertemplate="%{y}<br>%{x}<br>Load: %{z:.3f}<extra></extra>",
    ))
    
    fig.update_layout(
        height=max(300, len(layers) * 60),
        template="plotly_white",
        title=f"Expert load at step {selected_step}",
        annotations=super_annotations,
    )
    
    st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# Criticality Heatmap 
# =============================================================================

if crit_df is not None and len(crit_df) > 0:
    st.markdown("---")
    st.markdown("### Criticality")
    st.caption("How much the loss depends on each expert relative to its traffic, min-max normalized within "
               "each layer, so every row has a 0 and a 1. Pruning removes the lowest-scoring experts first; "
               "during the first 200 updates all scores are fixed at 1.")
    
    crit_step = crit_df[crit_df["step"] == selected_step]
    
    if len(crit_step) > 0:
        layers = sorted(crit_step["layer"].unique())
        experts = sorted(crit_step["expert"].unique())
        
        crit_matrix = np.zeros((len(layers), len(experts)))
        for i, layer in enumerate(layers):
            for j, expert in enumerate(experts):
                mask = (crit_step["layer"] == layer) & (crit_step["expert"] == expert)
                vals = crit_step.loc[mask, "criticality"]
                if len(vals) > 0:
                    crit_matrix[i, j] = vals.iloc[0]
        
        fig = go.Figure(data=go.Heatmap(
            z=crit_matrix,
            x=[f"Expert {e}" for e in experts],
            y=[f"Layer {l}" for l in layers],
            colorscale="Blues",
            zmin=0, zmax=1,
            colorbar=dict(title="Criticality"),
            hovertemplate="%{y}<br>%{x}<br>Criticality: %{z:.3f}<extra></extra>",
        ))
        
        fig.update_layout(
            height=max(300, len(layers) * 60),
            template="plotly_white",
            title=f"Criticality at step {selected_step}",
        )
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# Expert Specialization (from analysis output)
# =============================================================================

analysis = load_analysis()
if "specialization" in analysis:
    st.markdown("---")
    st.markdown("### Expert Specialization by Text Category")
    st.caption("Which experts activate for different types of text (code, math, narrative, etc.).")
    
    spec_data = analysis["specialization"]
    categories = spec_data.get("categories", [])
    routing_by_cat = spec_data.get("routing_by_category", {})
    
    if routing_by_cat:
        # Let user pick a layer
        available_layers = list(routing_by_cat.keys())
        selected_layer = st.selectbox("Select layer", available_layers, key="spec_layer")
        
        layer_routing = routing_by_cat[selected_layer]
        
        # Build matrix: categories × experts
        cat_names = list(layer_routing.keys())
        num_experts = len(list(layer_routing.values())[0])
        
        matrix = np.array([layer_routing[cat] for cat in cat_names])
        
        fig = go.Figure(data=go.Heatmap(
            z=matrix,
            x=[f"Expert {e}" for e in range(num_experts)],
            y=cat_names,
            colorscale="Blues",
            colorbar=dict(title="Load"),
        ))
        fig.update_layout(height=400, template="plotly_white",
                         title=f"Layer {selected_layer}: Expert Activation by Category")
        st.plotly_chart(fig, use_container_width=True)
        
        # Specialization scores
        spec_scores = spec_data.get("specialization_scores", {})
        if selected_layer in spec_scores:
            scores = spec_scores[selected_layer]
            st.markdown("**Specialization Scores** (0 = generalist, 1 = specialist)")
            
            cols = st.columns(num_experts)
            for e in range(num_experts):
                with cols[e]:
                    score = scores[e] if e < len(scores) else 0
                    # Color based on score
                    color = "🔴" if score > 0.5 else "🟡" if score > 0.3 else "🟢"
                    st.metric(f"Expert {e}", f"{score:.2f}", delta=None)

# =============================================================================
# Expert Weight Similarity
# =============================================================================

if "expert_similarity" in analysis:
    st.markdown("---")
    st.markdown("### Expert Weight Similarity")
    st.caption("Cosine similarity between expert weight vectors. High similarity = redundant experts.")
    
    sim_data = analysis["expert_similarity"]
    available_layers = list(sim_data.keys())
    
    if available_layers:
        sel_layer = st.selectbox("Layer", available_layers, key="sim_layer")
        sim_matrix = np.array(sim_data[sel_layer]["similarity_matrix"])
        
        num_e = sim_matrix.shape[0]
        fig = go.Figure(data=go.Heatmap(
            z=sim_matrix,
            x=[f"Expert {e}" for e in range(num_e)],
            y=[f"Expert {e}" for e in range(num_e)],
            colorscale="RdBu_r",
            zmid=0.5,
            colorbar=dict(title="Cosine Sim"),
        ))
        fig.update_layout(height=450, template="plotly_white",
                         title=f"Layer {sel_layer}: average similarity {sim_data[sel_layer]['avg_similarity']:.3f}")
        st.plotly_chart(fig, use_container_width=True)
        
        # Critical vs non-critical comparison
        crit_comp = sim_data[sel_layer].get("critical_vs_noncritical")
        if crit_comp:
            c1, c2, c3 = st.columns(3)
            c1.metric("Super Expert Internal Sim", f"{crit_comp['super_internal_sim']:.3f}")
            c2.metric("Normal Expert Internal Sim", f"{crit_comp['normal_internal_sim']:.3f}")
            c3.metric("Cross-Group Sim", f"{crit_comp['cross_group_sim']:.3f}")

if "specialization" not in analysis and "expert_similarity" not in analysis:
    st.markdown("---")
    st.caption("Specialization by text category and expert weight similarity appear here once "
               "`analysis_output/` exists: `python scripts/run_expert_analysis.py --checkpoint <path>`.")

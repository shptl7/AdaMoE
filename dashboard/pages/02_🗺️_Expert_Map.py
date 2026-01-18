"""
Page 2: Expert Utilization Heatmap
====================================
The "signature visualization" of the project.
Shows which experts are active across layers, with super experts highlighted.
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

st.set_page_config(page_title="Expert Map | AdaMoE", page_icon="🗺️", layout="wide")
st.title("🗺️ Expert Utilization Map")

run_name = run_selector(key="map_run")
if not run_name:
    st.stop()

routing_df = load_routing_logs(run_name)
crit_df = load_criticality_logs(run_name)

if routing_df is None:
    st.warning("No routing logs found. Train an MoE model first.")
    st.stop()

# =============================================================================
# Main Heatmap: Layers × Experts
# =============================================================================

st.markdown("### Expert Load Heatmap")
st.caption("Rows = MoE layers, Columns = experts. Color = fraction of tokens routed. ⭐ = super expert.")

steps = sorted(routing_df["step"].unique())
step_idx = st.slider("Training step", 0, len(steps)-1, len(steps)-1, key="heatmap_step")
selected_step = steps[step_idx]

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
        colorscale="Viridis",
        colorbar=dict(title="Load"),
        hovertemplate="Layer %{y}<br>%{x}<br>Load: %{z:.3f}<extra></extra>",
    ))
    
    fig.update_layout(
        height=max(300, len(layers) * 60),
        template="plotly_white",
        title=f"Step {selected_step}",
        annotations=super_annotations,
    )
    
    st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# Criticality Heatmap 
# =============================================================================

if crit_df is not None and len(crit_df) > 0:
    st.markdown("---")
    st.markdown("### Criticality Score Heatmap")
    st.caption("Higher criticality = more important to the model. These are the experts you don't want to prune.")
    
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
            colorscale="Hot",
            reversescale=True,
            colorbar=dict(title="Criticality"),
            hovertemplate="Layer %{y}<br>%{x}<br>Criticality: %{z:.3f}<extra></extra>",
        ))
        
        fig.update_layout(
            height=max(300, len(layers) * 60),
            template="plotly_white",
            title=f"Criticality Scores at Step {selected_step}",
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
                         title=f"Layer {sel_layer} — Avg similarity: {sim_data[sel_layer]['avg_similarity']:.3f}")
        st.plotly_chart(fig, use_container_width=True)
        
        # Critical vs non-critical comparison
        crit_comp = sim_data[sel_layer].get("critical_vs_noncritical")
        if crit_comp:
            c1, c2, c3 = st.columns(3)
            c1.metric("Super Expert Internal Sim", f"{crit_comp['super_internal_sim']:.3f}")
            c2.metric("Normal Expert Internal Sim", f"{crit_comp['normal_internal_sim']:.3f}")
            c3.metric("Cross-Group Sim", f"{crit_comp['cross_group_sim']:.3f}")

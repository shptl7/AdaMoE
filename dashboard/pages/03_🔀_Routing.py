"""
Page: Token Routing
===================
Type a sentence and see which experts each token is routed to.

Runs live inference when a checkpoint is available in checkpoints/<run>/latest.pt;
otherwise shows pre-computed routing maps from analysis_output/.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from dashboard.components.data_loader import load_analysis, discover_runs, get_run_info, group_key
st.title("🔀 Token Routing")
st.markdown("Type a sentence and see which two experts each token is sent to in every MoE layer. "
            "This needs a trained checkpoint, or routing maps pre-computed from one.")

# =============================================================================
# Input
# =============================================================================

runs = discover_runs()
available_ckpts = [r for r in runs if r.get("has_checkpoint")]
if not available_ckpts and not load_analysis().get("sample_routing_maps"):
    st.info(
        "No checkpoint or pre-computed routing maps are available for these runs. To use this page, "
        "put a checkpoint at `checkpoints/<run>/latest.pt` for live routing, or pre-compute maps with "
        "`python scripts/run_expert_analysis.py --checkpoint <path>`."
    )
    st.stop()

default_text = "The quick brown fox jumps over the lazy dog."

text_input = st.text_area(
    "Enter text to route through the model:",
    value=default_text,
    height=80,
    key="routing_text",
)

# Try live inference first, fall back to pre-computed samples
routing_map = None
use_live = False

if available_ckpts and st.checkbox("Use live inference (requires GPU)", value=False):
    run_name = st.selectbox(
        "Select model checkpoint",
        [r["name"] for r in available_ckpts],
        key="routing_model",
    )
    
    if st.button("🔀 Route tokens", type="primary"):
        run_info = get_run_info(run_name)
        
        with st.spinner("Running inference..."):
            try:
                import torch
                from transformers import AutoTokenizer
                from configs.train_config import DataConfig
                from src.model.transformer import AdaMoEConfig
                from src.model.adamoe_transformer import create_adamoe_model
                from src.evaluation.expert_analysis import get_token_routing_map
                
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                config = AdaMoEConfig()
                
                # Dropout strength only matters in training, so the variant alone rebuilds the model.
                key = group_key(run_name)
                variant = key[0] if key else "full"

                model = create_adamoe_model(config, variant=variant)
                ckpt = torch.load(run_info["checkpoint_path"],
                                  map_location="cpu", weights_only=False)
                model.load_state_dict(ckpt["model_state_dict"])
                model = model.to(device).eval()
                
                # The tokenizer the models were trained with (32K Llama 2 vocabulary).
                tokenizer = AutoTokenizer.from_pretrained(DataConfig().tokenizer_name)
                
                routing_map = get_token_routing_map(model, tokenizer, text_input, device)
                use_live = True
                st.success("Inference complete!")
                
            except Exception as e:
                st.error(f"Inference failed: {e}")
                st.info("Falling back to pre-computed samples.")

# Fall back to pre-computed samples
if routing_map is None:
    analysis = load_analysis()
    samples = analysis.get("sample_routing_maps", [])
    
    if samples:
        st.info("Showing pre-computed routing maps. Enable live inference for custom text.")
        
        sample_texts = [" ".join(s["tokens"][:10]) + "..." for s in samples]
        sample_idx = st.selectbox("Select sample", range(len(samples)),
                                   format_func=lambda i: sample_texts[i],
                                   key="sample_select")
        routing_map = samples[sample_idx]
    else:
        st.info("No pre-computed routing maps found. Tick live inference above to route your own text.")
        st.stop()

# =============================================================================
# Visualization
# =============================================================================

if routing_map is not None:
    tokens = routing_map["tokens"]
    layers_data = routing_map["layers"]
    
    if not layers_data:
        st.warning("No routing layers in this data.")
        st.stop()
    
    layer_keys = sorted(layers_data.keys(), key=lambda x: int(x) if isinstance(x, (int, str)) else 0)
    
    # ── Layer selector ──────────────────────────────────────
    st.markdown("### Token → Expert Routing")
    
    selected_layer = st.selectbox(
        "Select MoE layer",
        layer_keys,
        format_func=lambda x: f"Layer {x}",
        key="viz_layer",
    )
    
    layer_data = layers_data[selected_layer]
    expert_indices = layer_data["expert_indices"]  # (num_tokens, top_k)
    expert_weights = layer_data["expert_weights"]  # (num_tokens, top_k)
    router_probs = layer_data.get("router_probs", None)
    
    num_tokens = len(tokens)
    num_experts = len(router_probs[0]) if router_probs else max(max(r) for r in expert_indices) + 1
    
    # ── Token-Expert Assignment Chart ───────────────────────
    # Color each token by its primary expert
    colors = px.colors.qualitative.Set1
    
    # Build a visual: tokens on x-axis, colored by top-1 expert
    primary_experts = [indices[0] for indices in expert_indices]
    primary_weights = [weights[0] for weights in expert_weights]
    secondary_experts = [indices[1] if len(indices) > 1 else -1 for indices in expert_indices]
    
    # Limit to first 60 tokens for readability
    max_display = 60
    display_tokens = tokens[:max_display]
    display_primary = primary_experts[:max_display]
    display_weights = primary_weights[:max_display]
    display_secondary = secondary_experts[:max_display]
    
    # Create scatter plot: x = token position, y = expert ID
    fig = go.Figure()
    
    # Primary expert (large markers)
    for e in range(num_experts):
        mask = [i for i, pe in enumerate(display_primary) if pe == e]
        if mask:
            fig.add_trace(go.Scatter(
                x=mask,
                y=[e] * len(mask),
                mode="markers",
                name=f"Expert {e}",
                marker=dict(
                    size=[display_weights[i] * 25 + 8 for i in mask],
                    color=colors[e % len(colors)],
                    opacity=0.9,
                    line=dict(width=1, color="white"),
                ),
                text=[f"{display_tokens[i]}<br>Weight: {display_weights[i]:.2f}" for i in mask],
                hovertemplate="%{text}<extra>Expert " + str(e) + "</extra>",
            ))
    
    # Secondary expert (small markers, hollow)
    for e in range(num_experts):
        mask = [i for i, se in enumerate(display_secondary) if se == e]
        if mask:
            fig.add_trace(go.Scatter(
                x=mask,
                y=[e] * len(mask),
                mode="markers",
                name=f"Expert {e} (2nd)",
                marker=dict(
                    size=6,
                    color="white",
                    line=dict(width=2, color=colors[e % len(colors)]),
                ),
                showlegend=False,
                hovertemplate=f"Expert {e} (secondary)<extra></extra>",
            ))
    
    fig.update_layout(
        height=400,
        template="plotly_white",
        xaxis=dict(
            title="Token Position",
            tickmode="array",
            tickvals=list(range(len(display_tokens))),
            ticktext=[t.strip()[:8] for t in display_tokens],
            tickangle=45,
        ),
        yaxis=dict(
            title="Expert ID",
            tickmode="array",
            tickvals=list(range(num_experts)),
            dtick=1,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # ── Router Probability Heatmap ──────────────────────────
    if router_probs:
        st.markdown("### Full Router Probability Distribution")
        st.caption("Each cell shows the probability that a token is routed to an expert (before top-k selection).")
        
        probs_matrix = np.array(router_probs[:max_display])  # (tokens, experts)
        
        fig = go.Figure(data=go.Heatmap(
            z=probs_matrix.T,
            x=[f"{i}: {t.strip()[:8]}" for i, t in enumerate(display_tokens)],
            y=[f"Expert {e}" for e in range(num_experts)],
            colorscale="Blues",
            colorbar=dict(title="Prob"),
            hovertemplate="Token: %{x}<br>%{y}<br>Prob: %{z:.3f}<extra></extra>",
        ))
        
        fig.update_layout(
            height=max(250, num_experts * 40),
            template="plotly_white",
            xaxis=dict(tickangle=45),
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # ── Per-token detail ────────────────────────────────────
    st.markdown("### Token Detail")
    
    token_idx = st.slider(
        "Select token",
        0, len(display_tokens) - 1, 0,
        format_func=lambda i: f"{i}: '{display_tokens[i].strip()}'",
        key="token_detail",
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"**Token:** `{display_tokens[token_idx]}`")
        st.markdown(f"**Position:** {token_idx}")
        st.markdown(f"**Top-1 Expert:** {display_primary[token_idx]} "
                    f"(weight: {display_weights[token_idx]:.3f})")
        if display_secondary[token_idx] >= 0:
            st.markdown(f"**Top-2 Expert:** {display_secondary[token_idx]}")
    
    with col2:
        if router_probs and token_idx < len(router_probs):
            probs = router_probs[token_idx]
            fig = go.Figure(data=go.Bar(
                x=[f"E{e}" for e in range(len(probs))],
                y=probs,
                marker_color=[colors[e % len(colors)] for e in range(len(probs))],
            ))
            fig.update_layout(
                height=250,
                template="plotly_white",
                title=f"Router Probabilities for '{display_tokens[token_idx].strip()}'",
                yaxis_title="Probability",
            )
            st.plotly_chart(fig, use_container_width=True)

"""
AdaMoE Dashboard — Main App
==============================
Streamlit multi-page dashboard for visualizing MoE routing dynamics,
criticality estimation, and super expert behavior.

Launch:
    streamlit run dashboard/app.py

Deploy (free, one-click):
    1. Push to GitHub
    2. Go to share.streamlit.io
    3. Point to dashboard/app.py
    4. Deploy

The dashboard reads from:
    - logs/{run_name}/ and results/logs/{run_name}/ (routing and criticality logs)
    - eval_results/*.json and results/runs/*.json (per-run evaluation summaries)
    - analysis_output/*.json
    - checkpoints/                            (for interactive routing)
Local runs in logs/ and eval_results/ win over the shipped results/ on a name clash.
"""

import streamlit as st

# =============================================================================
# Page Config (must be first Streamlit call)
# =============================================================================

st.set_page_config(
    page_title="AdaMoE Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# Custom CSS
# =============================================================================

st.markdown("""
<style>
    /* Clean, modern look */
    .block-container { padding-top: 2rem; }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 20px;
        color: white;
        text-align: center;
        margin: 5px 0;
    }
    .metric-card h3 { margin: 0; font-size: 14px; opacity: 0.85; }
    .metric-card h1 { margin: 5px 0 0 0; font-size: 32px; }
    
    /* Super expert badge */
    .super-badge {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        border-radius: 8px;
        padding: 4px 12px;
        color: white;
        font-weight: bold;
        display: inline-block;
    }
    
    /* Section headers */
    .section-header {
        border-left: 4px solid #667eea;
        padding-left: 12px;
        margin: 20px 0 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# Sidebar
# =============================================================================

with st.sidebar:
    st.title("🧠 AdaMoE")
    st.caption("Criticality-targeted expert dropout for prunable Mixture-of-Experts")
    
    st.divider()
    
    st.markdown("### Navigation")
    st.markdown("""
    Use the pages in the sidebar to explore:
    
    - **📈 Training** — Loss curves & metrics
    - **🗺️ Expert Map** — Utilization heatmaps
    - **🔀 Routing** — Interactive token routing
    - **⭐ Super Experts** — Criticality analysis
    - **📊 Comparison** — Model comparison tables
    """)
    
    st.divider()
    
    st.markdown("### About")
    st.markdown("""
    AdaMoE trains Mixture-of-Experts transformers so that
    their expendable experts are known, and removable,
    by the end of training.

    Key idea: expert dropout targeted by an online,
    gradient-based estimate of each expert's criticality.
    """)
    
    st.divider()
    
    st.markdown(
        "💻 [GitHub](https://github.com/shptl7/AdaMoE)"
    )

# =============================================================================
# Main Page
# =============================================================================

st.title("🧠 AdaMoE: Adaptive Mixture-of-Experts")
st.markdown("### Training MoE models whose expendable experts can be pruned without fine-tuning")

st.divider()

# Key metrics row
col1, col2, col3, col4, col5 = st.columns(5)

# Try to load latest results
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dashboard.components.data_loader import load_eval_results

results = load_eval_results()
best_result = results.get("adamoe_full_s42") or next(
    (r for name, r in sorted(results.items()) if name.startswith("adamoe_full")), None)

if best_result:
    col1.metric("Val Perplexity", f"{best_result.get('val_perplexity', 0):.1f}")
    col2.metric("Total Params", f"{best_result.get('total_params_m', 0):.1f}M")
    col3.metric("Active Params", f"{best_result.get('active_params_m', 0):.1f}M")
    col4.metric("Super Experts", f"{best_result.get('num_super_experts', 'N/A')}")
    col5.metric("Cost of pruning 2 of 8", f"+{best_result.get('prune_degradation_at_2', 0):.1f}%",
                help="Val perplexity increase with the 2 least-critical experts removed "
                     "from every MoE layer (zero mode).")
else:
    col1.metric("Val Perplexity", "n/a")
    col2.metric("Total Params", "59.5M")
    col3.metric("Active Params", "31.2M")
    col4.metric("Super Experts", "n/a")
    col5.metric("Cost of pruning 2 of 8", "n/a")
    st.info("💡 Run training and evaluation to populate metrics. See the README for instructions.")

st.divider()

# How it works section
st.markdown("## How AdaMoE Works")

col_left, col_right = st.columns(2)

with col_left:
    st.markdown("""
    #### The Problem
    Standard MoE routing treats all experts equally and penalizes 
    *any* load imbalance. But research shows a tiny fraction of 
    experts are disproportionately critical — pruning just 3 out 
    of 6,144 can collapse a model.
    
    #### Our Solution
    AdaMoE estimates **expert criticality online** during training
    (EMA gradient magnitude divided by EMA utilization) and drops
    less critical experts more often. By the end of training the
    expendable experts are known and can be removed without
    fine-tuning.
    """)

with col_right:
    st.markdown("""
    #### Four Criticality-Driven Mechanisms
    1. **Routing Bias**: a learned bias on the router logits
    2. **Adaptive Capacity**: critical experts get more token slots
    3. **Modified Load Loss**: less penalty for imbalance toward
       critical experts
    4. **Targeted Expert Dropout**: non-critical experts are dropped
       more often during training

    Ablations show that only the targeted dropout matters for pruning:
    removing 2 of 8 experts per layer costs 4.7% instead of 25.5%
    for a standard MoE.
    """)

st.divider()

# Architecture diagram
st.markdown("## Architecture")
st.code("""
Input Tokens
    │
    ▼
┌─────────────────────────────────────────────┐
│  Token Embedding (32K vocab → 384 dim)      │
└─────────────────┬───────────────────────────┘
                  │
    ┌─────────────▼─────────────┐
    │  Layers 0-1: Dense        │  Standard Attention + SwiGLU FFN
    └─────────────┬─────────────┘
                  │
    ┌─────────────▼─────────────┐
    │  Layers 2-5: AdaMoE       │  Attention + Adaptive MoE (8 experts, top-2)
    │                           │
    │  ┌──────────────────┐     │  Criticality Estimator tracks
    │  │ Adaptive Router  │────▶│  gradient importance per expert.
    │  │ (crit-aware)     │     │  Less critical experts are dropped
    │  └──────────────────┘     │  more often during training.
    └─────────────┬─────────────┘
                  │
    ┌─────────────▼─────────────┐
    │  Layers 6-7: Dense        │  Standard Attention + SwiGLU FFN
    └─────────────┬─────────────┘
                  │
                  ▼
          LM Head → Logits
""", language=None)

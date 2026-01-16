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
    - logs/{run_name}/routing_logs.jsonl     
    - logs/{run_name}/criticality_logs.jsonl 
    - eval_results/*.json                    
    - analysis_output/*.json                 
    - checkpoints/                            (for interactive routing)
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
    st.caption("Adaptive Mixture-of-Experts with Super Expert Protection")
    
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
    AdaMoE introduces **criticality-aware routing** for 
    Mixture-of-Experts transformers.
    
    Key innovation: detect and protect critical 
    "super experts" during training using online 
    gradient-based importance estimation.
    """)
    
    st.divider()
    
    st.markdown(
        "💻 [GitHub](https://github.com/shptl7/AdaMoE)"
    )

# =============================================================================
# Main Page
# =============================================================================

st.title("🧠 AdaMoE: Adaptive Mixture-of-Experts")
st.markdown("### Detecting, Protecting, and Visualizing Critical Expert Pathways")

st.divider()

# Key metrics row
col1, col2, col3, col4, col5 = st.columns(5)

# Try to load latest results
import json
from pathlib import Path

results_path = Path("eval_results")
best_result = None

if results_path.exists():
    for f in sorted(results_path.glob("adamoe_full*.json")):
        with open(f) as fp:
            best_result = json.load(fp)
        break

if best_result:
    col1.metric("Val Perplexity", f"{best_result.get('val_perplexity', 'N/A'):.1f}")
    col2.metric("Total Params", f"{best_result.get('total_params_m', 0):.0f}M")
    col3.metric("Active Params", f"{best_result.get('active_params_m', 0):.0f}M")
    col4.metric("Super Experts", f"{best_result.get('num_super_experts', 'N/A')}")
    col5.metric("Downstream Avg", f"{best_result.get('downstream_avg', 0):.1f}%")
else:
    col1.metric("Val Perplexity", "—")
    col2.metric("Total Params", "~520M")
    col3.metric("Active Params", "~192M")
    col4.metric("Super Experts", "—")
    col5.metric("Downstream Avg", "—")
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
    using gradient-based importance signals, then adapts routing 
    to protect critical experts.
    """)

with col_right:
    st.markdown("""
    #### Four Components
    1. **Criticality Estimator** — Tracks gradient magnitude per expert 
       via EMA, normalized by utilization
    2. **Adaptive Capacity** — Critical experts get more token slots
    3. **Modified Load Loss** — Less penalty for imbalance toward 
       critical experts
    4. **Expert Dropout** — Regularize non-critical experts to 
       build redundancy
    """)

st.divider()

# Architecture diagram
st.markdown("## Architecture")
st.code("""
Input Tokens
    │
    ▼
┌─────────────────────────────────────────────┐
│  Token Embedding (32K vocab → 1024 dim)     │
└─────────────────┬───────────────────────────┘
                  │
    ┌─────────────▼─────────────┐
    │  Layers 0-2: Dense        │  Standard Attention + SwiGLU FFN
    └─────────────┬─────────────┘
                  │
    ┌─────────────▼─────────────┐
    │  Layers 3-8: AdaMoE       │  Attention + Adaptive MoE (8 experts, top-2)
    │                           │
    │  ┌──────────────────┐     │  Criticality Estimator tracks
    │  │ Adaptive Router  │────▶│  gradient importance per expert.
    │  │ (crit-aware)     │     │  Router biases toward critical experts.
    │  └──────────────────┘     │  Non-critical experts get dropout.
    └─────────────┬─────────────┘
                  │
    ┌─────────────▼─────────────┐
    │  Layers 9-11: Dense       │  Standard Attention + SwiGLU FFN
    └─────────────┬─────────────┘
                  │
                  ▼
          LM Head → Logits
""", language=None)

"""
AdaMoE Dashboard
================
Streamlit multi-page dashboard for the AdaMoE experiments.

Launch from the project root:
    streamlit run dashboard/app.py

Reads:
    - results/reeval/ and results/finetune/   (Home and Results pages)
    - logs/{run_name}/ and results/logs/{run_name}/ routing and criticality logs   (per-run pages)
    - analysis_output/*.json, checkpoints/   (optional, for Expert Map and Token Routing)
Local runs in logs/ win over the shipped results/logs/ on a name clash.
"""

import sys
from pathlib import Path

import streamlit as st

# Pages import dashboard.components, so the project root must be importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

st.set_page_config(
    page_title="AdaMoE Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = Path(__file__).resolve().parent / "pages"
st.navigation({
    "Overview": [
        st.Page(pages / "home.py", title="Home", icon="🧠", default=True),
        st.Page(pages / "results.py", title="Results", icon="🧪"),
    ],
    "One run": [
        st.Page(pages / "01_📈_Training.py", title="Routing Health", icon="📈"),
        st.Page(pages / "02_🗺️_Expert_Map.py", title="Expert Map", icon="🗺️"),
        st.Page(pages / "04_⭐_Super_Experts.py", title="Criticality", icon="⭐"),
        st.Page(pages / "03_🔀_Routing.py", title="Token Routing", icon="🔀"),
    ],
}).run()

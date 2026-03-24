"""
Dashboard Data Loader
======================
Centralized data loading with Streamlit caching.
All pages import from here to avoid redundant I/O.
"""

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import streamlit as st
import pandas as pd
import numpy as np

# Local training writes logs/ and eval_results/; the repo ships the experiment
# results under results/. Both are read, and a local run wins on a name clash.
LOG_DIRS = ("logs", "results/logs")
EVAL_DIRS = ("eval_results", "results/runs")

# Shipped experiment results, resolved from this file so the Home and Results
# pages work whatever directory streamlit is launched from.
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
RUN_RE = re.compile(r"adamoe_(.+?)(?:_d([\d.]+))?_s(\d+)$")
NO_DROPOUT = {"baseline", "no_dropout"}
VARIANT_NAMES = {
    "baseline": "Standard MoE", "full": "AdaMoE", "no_dropout": "AdaMoE, no dropout",
    "uniform_drop": "Uniform dropout", "no_bias": "AdaMoE, no bias",
    "no_capacity": "AdaMoE, no adaptive capacity", "no_loss": "AdaMoE, no modified loss",
}


def _run_dir(run_name: str, logs_dir: Optional[str]) -> Optional[Path]:
    for d in ([logs_dir] if logs_dir else LOG_DIRS):
        if (Path(d) / run_name).is_dir():
            return Path(d) / run_name
    return None


# =============================================================================
# Discover available runs
# =============================================================================

@st.cache_data(ttl=60)
def discover_runs(logs_dir: Optional[str] = None, ckpt_dir: str = "checkpoints") -> List[dict]:
    """Find all training runs with available logs."""
    runs = []
    seen = set()
    run_dirs = [p for d in ([logs_dir] if logs_dir else LOG_DIRS) if Path(d).exists()
                for p in sorted(Path(d).iterdir())]

    for run_dir in run_dirs:
        if not run_dir.is_dir() or run_dir.name in seen:
            continue
        seen.add(run_dir.name)

        run_info = {
            "name": run_dir.name,
            "path": str(run_dir),
            "has_routing": (run_dir / "routing_logs.jsonl").exists(),
            "has_criticality": (run_dir / "criticality_logs.jsonl").exists(),
            "has_checkpoint": False,
        }
        
        ckpt_path = Path(ckpt_dir) / run_dir.name / "latest.pt"
        run_info["has_checkpoint"] = ckpt_path.exists()
        run_info["checkpoint_path"] = str(ckpt_path)
        
        runs.append(run_info)
    
    return runs


# =============================================================================
# Load routing logs → DataFrame
# =============================================================================

@st.cache_data(ttl=300)
def load_routing_logs(run_name: str, logs_dir: Optional[str] = None) -> Optional[pd.DataFrame]:
    """
    Load routing_logs.jsonl into a tidy DataFrame.

    Returns DataFrame with columns:
        step, layer, expert, load, entropy, aux_loss, dropped
    """
    run_dir = _run_dir(run_name, logs_dir)
    if run_dir is None or not (run_dir / "routing_logs.jsonl").exists():
        return None
    log_path = run_dir / "routing_logs.jsonl"
    
    records = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            step = entry["step"]
            
            for key, data in entry.items():
                if not key.startswith("layer_"):
                    continue
                layer_idx = int(key.replace("layer_", ""))
                
                loads = data.get("loads", [])
                entropy = data.get("entropy", 0)
                aux_loss = data.get("aux_loss", 0)
                dropped = data.get("dropped", 0)
                
                for expert_id, load_val in enumerate(loads):
                    records.append({
                        "step": step,
                        "layer": layer_idx,
                        "expert": expert_id,
                        "load": load_val,
                        "entropy": entropy,
                        "aux_loss": aux_loss,
                        "dropped": dropped,
                    })
    
    if not records:
        return None
    
    return pd.DataFrame(records)


# =============================================================================
# Load criticality logs → DataFrame
# =============================================================================

@st.cache_data(ttl=300)
def load_criticality_logs(run_name: str, logs_dir: Optional[str] = None) -> Optional[pd.DataFrame]:
    """
    Load criticality_logs.jsonl into a tidy DataFrame.

    Returns DataFrame with columns:
        step, layer, expert, criticality, is_super, grad_norm, capacity
    """
    run_dir = _run_dir(run_name, logs_dir)
    if run_dir is None or not (run_dir / "criticality_logs.jsonl").exists():
        return None
    log_path = run_dir / "criticality_logs.jsonl"
    
    records = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            step = entry["step"]
            
            for key, data in entry.items():
                if not key.startswith("layer_"):
                    continue
                layer_idx = int(key.replace("layer_", ""))
                
                crits = data.get("criticality", [])
                supers = data.get("is_super", [])
                grads = data.get("grad_norms", [])
                caps = data.get("capacities", [])
                
                n_experts = len(crits) if crits else 0
                for e in range(n_experts):
                    records.append({
                        "step": step,
                        "layer": layer_idx,
                        "expert": e,
                        "criticality": crits[e] if e < len(crits) else 0,
                        "is_super": supers[e] if e < len(supers) else False,
                        "grad_norm": grads[e] if e < len(grads) else 0,
                        "capacity": caps[e] if e < len(caps) else 0,
                    })
    
    if not records:
        return None
    
    return pd.DataFrame(records)


# =============================================================================
# Load evaluation results
# =============================================================================

@st.cache_data(ttl=300)
def load_eval_results(results_dir: Optional[str] = None) -> Dict[str, dict]:
    """Load all evaluation result JSONs."""
    results = {}
    # Reversed so the local directory, read last, wins on a name clash.
    for d in reversed([results_dir] if results_dir else EVAL_DIRS):
        for f in sorted(Path(d).glob("*.json")):
            with open(f) as fp:
                results[f.stem] = json.load(fp)

    return results


# =============================================================================
# Load analysis output
# =============================================================================

@st.cache_data(ttl=300)
def load_analysis(analysis_dir: str = "analysis_output") -> dict:
    """Load expert analysis JSONs."""
    analysis = {}
    path = Path(analysis_dir)
    
    if not path.exists():
        return analysis
    
    for f in path.glob("*.json"):
        with open(f) as fp:
            analysis[f.stem] = json.load(fp)
    
    return analysis


# =============================================================================
# Load W&B-style training metrics from logs
# =============================================================================

@st.cache_data(ttl=300)
def load_training_metrics(run_name: str, logs_dir: Optional[str] = None) -> Optional[pd.DataFrame]:
    """
    Attempt to load training metrics.
    
    Tries multiple sources:
    1. wandb export (if available)
    2. Custom CSV/JSON logs
    3. Reconstruct from routing logs (step + aux_loss only)
    """
    # Try routing logs as fallback (always available for MoE runs)
    routing_df = load_routing_logs(run_name, logs_dir)
    if routing_df is not None:
        # Aggregate per step
        step_data = routing_df.groupby("step").agg({
            "entropy": "mean",
            "aux_loss": "first",
            "dropped": "sum",
            "load": "std",
        }).reset_index()
        step_data.columns = ["step", "avg_entropy", "aux_loss", "total_dropped", "load_std"]
        return step_data
    
    return None


# =============================================================================
# Utility: Run selector widget
# =============================================================================

def run_selector(key: str = "run_select", allow_multiple: bool = False):
    """
    Streamlit widget for selecting training run(s).
    Returns selected run name(s).
    """
    runs = discover_runs()
    
    if not runs:
        st.warning("No training runs found in `logs/` or `results/logs/`. Train a model first!")
        return None if not allow_multiple else []
    
    run_names = [r["name"] for r in runs]
    
    if allow_multiple:
        selected = st.multiselect(
            "Select runs to compare",
            run_names,
            default=run_names[:3] if len(run_names) >= 3 else run_names,
            key=key,
            format_func=run_label,
        )
        return selected
    else:
        # Open on the headline run; logs/ can also hold folders without logs.
        with_logs = [r["name"] for r in runs if r["has_routing"]]
        default = ("adamoe_full_s42" if "adamoe_full_s42" in run_names
                   else with_logs[0] if with_logs else run_names[-1])
        selected = st.selectbox(
            "Select training run",
            run_names,
            index=run_names.index(default),
            key=key,
            format_func=run_label,
        )
        return selected


def get_run_info(run_name: str) -> Optional[dict]:
    """Get info for a specific run."""
    runs = discover_runs()
    for r in runs:
        if r["name"] == run_name:
            return r
    return None


# =============================================================================
# Experiment results: groups of seeded runs
# =============================================================================

def group_key(run_name: str) -> Optional[Tuple[str, float]]:
    """(variant, dropout strength) for a seeded run name, None for anything else."""
    m = RUN_RE.fullmatch(run_name)
    if m is None or m.group(1) not in VARIANT_NAMES:
        return None
    variant, delta = m.group(1), m.group(2)
    return variant, 0.0 if variant in NO_DROPOUT else float(delta or 0.1)


def group_label(key: Tuple[str, float]) -> str:
    """Readable name for a (variant, dropout strength) group."""
    variant, delta = key
    name = VARIANT_NAMES[variant]
    return name if variant in NO_DROPOUT else f"{name}, δ={delta:g}"


def run_label(run_name: str) -> str:
    """Readable name for a run, keeping the folder name; unseeded names pass through."""
    key = group_key(run_name)
    if key is None:
        return run_name
    return f"{group_label(key)}, seed {RUN_RE.fullmatch(run_name).group(3)} ({run_name})"


@st.cache_data(ttl=300)
def load_reeval_groups() -> Dict[Tuple[str, float], List[dict]]:
    """Re-evaluation JSONs (both pruning modes, all rankings) grouped by variant and delta."""
    groups = defaultdict(list)
    for f in sorted((RESULTS_DIR / "reeval").glob("*.json")):
        r = json.loads(f.read_text())
        key = group_key(r["run"])
        if key is not None:
            groups[key].append(r)
    return dict(groups)


@st.cache_data(ttl=300)
def load_finetune_curves() -> Dict[Tuple[str, int], Dict[int, List[float]]]:
    """Fine-tuning perplexities per (variant, experts pruned) and token budget in millions."""
    path = RESULTS_DIR / "finetune" / "finetune_runs.csv"
    if not path.exists():
        return {}
    out = defaultdict(lambda: defaultdict(list))
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for budget in (0, 10, 20, 40):
                out[(row["variant"], int(row["prune"]))][budget].append(float(row[f"ppl@{budget}M"]))
    return {k: dict(v) for k, v in out.items()}


def pruned_ppl(r: dict, k: int, ranking: str, mode: str) -> float:
    """Val perplexity with k experts removed per MoE layer; random is the mean over draws."""
    p = r["pruning"][mode][ranking]
    if ranking == "random":
        return statistics.mean(d["perplexities"][str(k)] for d in p["draws"])
    return p["perplexities"][str(k)]


def pruned_pct(r: dict, k: int, ranking: str, mode: str) -> float:
    """Percent increase over the run's unpruned perplexity with k experts removed."""
    return 0.0 if k == 0 else r["pruning"][mode][ranking]["degradation_pct"][str(k)]

"""
Tests for the dashboard's results helpers (run naming, grouping, pruning numbers).

Skipped when Streamlit is not installed, since the dashboard loader imports it.

    pytest tests/test_dashboard_data.py -v
"""
import statistics
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("pandas")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard.components.data_loader import (
    group_key,
    load_finetune_curves,
    load_reeval_groups,
    pruned_pct,
    pruned_ppl,
    run_label,
)


def test_group_key_parses_seeded_runs():
    assert group_key("adamoe_full_s42") == ("full", 0.1)
    assert group_key("adamoe_full_d0.5_s43") == ("full", 0.5)
    assert group_key("adamoe_baseline_s44") == ("baseline", 0.0)
    assert group_key("adamoe_uniform_drop_d0.2_s42") == ("uniform_drop", 0.2)


def test_group_key_rejects_other_folder_names():
    for name in ("moe_baseline_v1", "AdaMoE_smoke", "adamoe_full_v1", "adamoe_full_demo"):
        assert group_key(name) is None


def test_run_label_names_seeded_runs_and_passes_others_through():
    assert run_label("adamoe_full_s42") == "AdaMoE, δ=0.1, seed 42 (adamoe_full_s42)"
    assert run_label("adamoe_baseline_s43") == "Standard MoE, seed 43 (adamoe_baseline_s43)"
    assert run_label("moe_baseline_v1") == "moe_baseline_v1"


def test_reeval_groups_reproduce_the_report_numbers():
    groups = load_reeval_groups()
    assert len(groups) == 13
    assert len(groups[("full", 0.1)]) == 3

    def cost2(key):
        return statistics.mean(pruned_pct(r, 2, "least_critical", "mask") for r in groups[key])

    # Table 1 of TECHNICAL_REPORT.md: removing 2 of 8 experts, mask mode.
    assert round(cost2(("baseline", 0.0)), 1) == 25.5
    assert round(cost2(("full", 0.1)), 1) == 4.7


def test_pruned_numbers_handle_random_draws_and_no_pruning():
    r = load_reeval_groups()[("full", 0.1)][0]
    draws = r["pruning"]["zero"]["random"]["draws"]
    assert pruned_ppl(r, 3, "random", "zero") == statistics.mean(d["perplexities"]["3"] for d in draws)
    assert pruned_pct(r, 0, "least_critical", "mask") == 0.0


def test_finetune_curves_match_the_report():
    curves = load_finetune_curves()
    assert len(curves[("baseline", 4)][40]) == 3
    assert round(statistics.mean(curves[("baseline", 4)][40]), 2) == 39.49

"""Build the report's tables and figures from the committed experiment summaries.

Reads results/ (runs/, reeval/, finetune/, logs/) and writes:
    results/tables/*.csv and *.md   tables quoted in TECHNICAL_REPORT.md and README.md
    assets/*.png                    figures

    python scripts/make_report_figures.py

Unless a table says otherwise, numbers are mean ± std over seeds, pruning removes
the least-critical experts in mask mode, and p-values are two-sided Welch t-tests
over per-seed values.
"""

import csv
import json
import logging
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
ASSETS = ROOT / "assets"

log = logging.getLogger("make_report_figures")

RUN_RE = re.compile(r"(adamoe|dense)_(?:(.+?)(?:_d([\d.]+))?_)?s(\d+)$")
# Expert dropout strength each variant trains with when --delta is not given.
DEFAULT_DELTA = {"baseline": 0.0, "no_dropout": 0.0, "crit_only": 0.0, "dense": 0.0}

# One color and marker per entity, the same in every figure.
STYLE = {
    "full": ("#2a78d6", "o", "AdaMoE (targeted dropout)"),
    "baseline": ("#eb6834", "s", "Standard MoE"),
    "uniform_drop": ("#1baf7a", "D", "Uniform dropout"),
    "no_dropout": ("#eda100", "^", "AdaMoE, no dropout"),
}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
RANKINGS = ("least_critical", "least_used", "random", "most_critical")
# (variant, delta, experts pruned) -> label offset in points, for points whose
# default label would land on a neighbour's in the dropout-strength figure.
DELTA_LABEL_OFFSETS = {("full", 0.05, 4): (-28, -3), ("uniform_drop", 0.1, 4): (6, 4),
                       ("uniform_drop", 0.1, 2): (5, 6), ("uniform_drop", 0.2, 2): (5, 6)}


def parse_run(name: str) -> tuple[str, float, int]:
    """Split a run name like adamoe_full_d0.5_s42 into (variant, delta, seed)."""
    m = RUN_RE.fullmatch(name)
    if m is None:
        raise ValueError(f"unrecognized run name: {name}")
    model, variant, delta, seed = m.groups()
    variant = variant or model
    if delta is None:
        delta = DEFAULT_DELTA.get(variant, 0.1)
    return variant, float(delta), int(seed)


def load_group(sub: str) -> dict[tuple[str, float], list[dict]]:
    """Load results/<sub>/*.json grouped by (variant, delta)."""
    groups = defaultdict(list)
    for f in sorted((RESULTS / sub).glob("*.json")):
        variant, delta, _ = parse_run(f.stem)
        groups[(variant, delta)].append(json.loads(f.read_text()))
    return groups


def pruned_ppl(r: dict, k: int, ranking: str = "least_critical", mode: str = "mask") -> float:
    """Absolute perplexity with k experts removed per MoE layer (re-eval JSON)."""
    p = r["pruning"][mode][ranking]
    if ranking == "random":
        return st.mean(d["perplexities"][str(k)] for d in p["draws"])
    return p["perplexities"][str(k)]


def degradation(r: dict, k: int, ranking: str = "least_critical", mode: str = "mask") -> float:
    """Percent increase over the run's own unpruned perplexity (re-eval JSON)."""
    return r["pruning"][mode][ranking]["degradation_pct"][str(k)]


def fmt(values: list[float], digits: int = 1) -> str:
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{st.mean(values):.{digits}f} ± {st.stdev(values):.{digits}f}"


def welch_p(a: list[float], b: list[float]) -> float:
    return float(ttest_ind(a, b, equal_var=False).pvalue)


def write_table(name: str, header: list[str], rows: list[list], note: str) -> None:
    """Write results/tables/<name>.csv and a Markdown copy with a one-line note."""
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    (TABLES / f"{name}.md").write_text(note + "\n\n" + "\n".join(md) + "\n", encoding="utf-8")
    log.info("wrote %s", TABLES / f"{name}.csv")


def main_table(runs: dict, reeval: dict) -> None:
    rows = []
    dense = runs[("dense", 0.0)][0]
    rows.append(["Dense", 1, f"{dense['total_params_m']:.1f}", f"{dense['active_params_m']:.1f}",
                 f"{dense['val_perplexity']:.2f}", "n/a", "n/a", "n/a"])
    for key, label in ((("baseline", 0.0), "Standard MoE"), (("no_dropout", 0.0), "AdaMoE, no dropout"),
                       (("full", 0.1), "AdaMoE")):
        rs, tr = reeval[key], runs[key][0]
        rows.append([label, len(rs), f"{tr['total_params_m']:.1f}", f"{tr['active_params_m']:.1f}",
                     fmt([r["val_perplexity"] for r in rs], 2),
                     fmt([degradation(r, 2) for r in rs]), fmt([degradation(r, 4) for r in rs]),
                     fmt([degradation(r, 2, mode="zero") for r in rs])])
    p = welch_p([degradation(r, 2) for r in reeval[("full", 0.1)]],
                [degradation(r, 2) for r in reeval[("baseline", 0.0)]])
    write_table("main", ["Model", "Seeds", "Total params (M)", "Active params (M)", "Val PPL",
                         "+% PPL, 2 pruned", "+% PPL, 4 pruned", "+% PPL, 2 pruned (zero mode)"],
                rows, f"AdaMoE vs standard MoE, 2 pruned: p = {p:.4f}.")


def ablation_table(reeval: dict) -> None:
    order = [("baseline", 0.0, "Standard MoE (all off)"), ("full", 0.1, "AdaMoE (all on)"),
             ("no_bias", 0.1, "without routing bias"), ("no_capacity", 0.1, "without adaptive capacity"),
             ("no_loss", 0.1, "without modified loss"), ("no_dropout", 0.0, "without expert dropout"),
             ("uniform_drop", 0.1, "dropout not targeted (uniform)")]
    rows = []
    for variant, delta, label in order:
        rs = reeval[(variant, delta)]
        rows.append([label, len(rs), fmt([r["val_perplexity"] for r in rs], 2),
                     fmt([degradation(r, 2) for r in rs]), fmt([degradation(r, 4) for r in rs]),
                     fmt([degradation(r, 2, "random") for r in rs]),
                     fmt([degradation(r, 2, "most_critical") for r in rs])])
    write_table("ablations", ["Variant", "Seeds", "Val PPL", "+% least-critical, 2", "+% least-critical, 4",
                              "+% random, 2", "+% most-critical, 2"],
                rows, "Random pruning is averaged over 5 draws per seed.")


def delta_table(reeval: dict) -> None:
    rows = []
    family = [("no_dropout", 0.0)] + sorted(k for k in reeval if k[0] == "full")
    family += sorted(k for k in reeval if k[0] == "uniform_drop")
    for variant, delta in family:
        rs = reeval[(variant, delta)]
        label = "targeted" if variant in ("full", "no_dropout") else "uniform"
        rows.append([label, delta, len(rs), fmt([r["val_perplexity"] for r in rs], 2),
                     fmt([pruned_ppl(r, 2) for r in rs], 2), fmt([degradation(r, 2) for r in rs]),
                     fmt([pruned_ppl(r, 4) for r in rs], 2), fmt([degradation(r, 4) for r in rs])])
    ppl = {k: [pruned_ppl(r, 2) for r in v] for k, v in reeval.items()}
    ppl4 = {k: [pruned_ppl(r, 4) for r in v] for k, v in reeval.items()}
    note = ("Targeted at delta = 0 is the no-dropout variant. "
            f"2 pruned, delta 0.2 vs 0.1: p = {welch_p(ppl[('full', 0.2)], ppl[('full', 0.1)]):.3f}; "
            f"0.2 vs 0.5: p = {welch_p(ppl[('full', 0.2)], ppl[('full', 0.5)]):.3f}. "
            f"4 pruned, 0.5 vs 0.2: p = {welch_p(ppl4[('full', 0.5)], ppl4[('full', 0.2)]):.3f}; "
            f"0.5 vs 0.1: p = {welch_p(ppl4[('full', 0.5)], ppl4[('full', 0.1)]):.4f}.")
    write_table("delta", ["Dropout", "delta", "Seeds", "Val PPL", "PPL, 2 pruned", "+%, 2 pruned",
                          "PPL, 4 pruned", "+%, 4 pruned"], rows, note)


def control_table(reeval: dict) -> None:
    rows = []
    for delta in (0.1, 0.5):
        a, b = reeval[("full", delta)], reeval[("uniform_drop", delta)]
        rows.append([delta, "unpruned", fmt([r["val_perplexity"] for r in a], 2),
                     fmt([r["val_perplexity"] for r in b], 2),
                     f"{welch_p([r['val_perplexity'] for r in a], [r['val_perplexity'] for r in b]):.3f}"])
        for ranking in RANKINGS:
            x, y = [pruned_ppl(r, 4, ranking) for r in a], [pruned_ppl(r, 4, ranking) for r in b]
            rows.append([delta, ranking.replace("_", "-"), fmt(x, 2), fmt(y, 2), f"{welch_p(x, y):.4f}"])
    write_table("control", ["delta", "Pruning ranking (4 removed)", "Targeted PPL", "Uniform PPL", "p"],
                rows, "Targeted and uniform dropout drop the same expected number of experts.")


def ranking_table(reeval: dict) -> None:
    order = [("baseline", 0.0, "Standard MoE"), ("no_dropout", 0.0, "AdaMoE, no dropout"),
             ("full", 0.1, "AdaMoE, dropout 0.1"), ("uniform_drop", 0.1, "Uniform dropout 0.1"),
             ("full", 0.5, "AdaMoE, dropout 0.5"), ("uniform_drop", 0.5, "Uniform dropout 0.5")]
    rows = []
    for variant, delta, label in order:
        rs = reeval[(variant, delta)]
        rows.append([label, len(rs), *(fmt([degradation(r, 2, ranking) for r in rs]) for ranking in RANKINGS)])
    write_table("rankings", ["Model", "Seeds", *(f"+% {r.replace('_', '-')}, 2" for r in RANKINGS)],
                rows, "Which experts to remove: percent perplexity increase with 2 of 8 removed per layer.")


def load_finetune() -> dict[tuple[str, int], dict[str, list[float]]]:
    """Per (variant, prune): perplexity lists for each fine-tune budget column."""
    out = defaultdict(lambda: defaultdict(list))
    with open(RESULTS / "finetune" / "finetune_runs.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for col, val in row.items():
                if col.startswith("ppl@"):
                    out[(row["variant"], int(row["prune"]))][col].append(float(val))
    return out


def finetune_table(ft: dict, reeval: dict) -> None:
    cols = ["ppl@0M", "ppl@10M", "ppl@20M", "ppl@40M"]
    rows = [[{"baseline": "Standard MoE", "full": "AdaMoE"}[v], k, *(fmt(ft[(v, k)][c], 2) for c in cols)]
            for v, k in sorted(ft)]
    p4 = welch_p(ft[("full", 4)]["ppl@40M"], ft[("baseline", 4)]["ppl@40M"])
    p2 = welch_p(ft[("full", 2)]["ppl@40M"], ft[("baseline", 2)]["ppl@40M"])
    # Stronger dropout without any fine-tuning, against the fine-tuned models.
    d5 = [pruned_ppl(r, 4) for r in reeval[("full", 0.5)]]
    d2 = [pruned_ppl(r, 2) for r in reeval[("full", 0.2)]]
    note = (f"After 40M tokens, AdaMoE vs standard MoE: 2 pruned p = {p2:.3f}, 4 pruned p = {p4:.4f}. "
            f"Without fine-tuning, AdaMoE at delta 0.5 with 4 pruned ({st.mean(d5):.2f}) vs fine-tuned "
            f"standard MoE: p = {welch_p(d5, ft[('baseline', 4)]['ppl@40M']):.3f}, vs fine-tuned AdaMoE "
            f"(delta 0.1): p = {welch_p(d5, ft[('full', 4)]['ppl@40M']):.3f}. AdaMoE at delta 0.2 with "
            f"2 pruned ({st.mean(d2):.2f}) vs fine-tuned standard MoE: "
            f"p = {welch_p(d2, ft[('baseline', 2)]['ppl@40M']):.3f}.")
    write_table("finetune", ["Model", "Experts pruned", "No fine-tune", "10M tokens", "20M tokens",
                             "40M tokens"], rows, note)


def stability_table() -> None:
    """When does each layer's set of 4 least-critical experts stop changing?"""
    labels = {"adamoe_baseline_s42": "Standard MoE", "adamoe_no_dropout_s42": "AdaMoE, no dropout",
              "adamoe_uniform_drop_s42": "Uniform dropout 0.1", "adamoe_full_s42": "AdaMoE, dropout 0.1",
              "adamoe_full_d0.5_s42": "AdaMoE, dropout 0.5"}
    rows = []
    for run, label in labels.items():
        lines = (RESULTS / "logs" / run / "criticality_logs.jsonl").read_text().splitlines()
        entries = [json.loads(line) for line in lines]
        layers = sorted(k for k in entries[-1] if k.startswith("layer_"))

        def bottom4(entry: dict, layer: str) -> set[int]:
            c = entry[layer]["criticality"]
            return set(sorted(range(len(c)), key=lambda i: c[i])[:4])

        final = {layer: bottom4(entries[-1], layer) for layer in layers}
        last_change = [max([e["step"] for e in entries if bottom4(e, layer) != final[layer]],
                           default=entries[0]["step"]) for layer in layers]
        at_1000 = min(entries, key=lambda e: abs(e["step"] - 1000))
        overlap = sum(len(bottom4(at_1000, layer) & final[layer]) for layer in layers) / (4 * len(layers))
        rows.append([label, *last_change, f"{overlap:.2f}"])
    write_table("ranking_stability",
                ["Run (seed 42)", *(f"Last change, {layer.replace('_', ' ')}" for layer in layers),
                 "Overlap with final set at step 1000"],
                rows, "Step after which the set of 4 least-critical experts never changes again. "
                "Logs are sampled every 40 steps.")


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def new_figure(ncols: int, title: str, subtitle: str, width: float = 5.2):
    fig, axes = plt.subplots(1, ncols, figsize=(width * ncols, 4.0), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    fig.suptitle(title, x=0.01, y=1.02, ha="left", fontsize=12, color=INK, weight="bold")
    fig.text(0.01, 0.955, subtitle, ha="left", fontsize=9, color=MUTED)
    for ax in axes[0]:
        style_axes(ax)
    return fig, axes[0]


def save(fig, name: str) -> None:
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / name, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    log.info("wrote %s", ASSETS / name)


def mean_std(values: list[float]) -> tuple[float, float]:
    return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0)


def fig_pruning(reeval: dict) -> None:
    fig, (ax,) = new_figure(1, "Perplexity cost of pruning the least-critical experts",
                            "Mask mode (tokens re-route to surviving experts). Mean ± std over 3 seeds.",
                            width=6.4)
    ks = range(5)
    for variant, delta in (("baseline", 0.0), ("no_dropout", 0.0), ("uniform_drop", 0.1), ("full", 0.1)):
        color, marker, label = STYLE[variant]
        rs = reeval[(variant, delta)]
        stats = [mean_std([0.0 if k == 0 else degradation(r, k) for r in rs]) for k in ks]
        ax.errorbar(ks, [m for m, _ in stats], yerr=[s for _, s in stats], color=color, marker=marker,
                    ms=6, lw=1.6, capsize=3, label=label, mec=SURFACE, mew=1)
        ax.annotate(label, (4, stats[-1][0]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set(xlabel="Experts removed per MoE layer (of 8)", ylabel="Increase in val perplexity (%)",
           xticks=list(ks), xlim=(-0.2, 5.6))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "pruning_robustness.png")


def fig_delta(reeval: dict) -> None:
    fig, axes = new_figure(2, "Dropout strength trades unpruned quality for prunability",
                           "Each point is one dropout strength (labelled). Mask mode, least-critical "
                           "pruning. Error bars where 3 seeds exist.")
    targeted = [("no_dropout", 0.0)] + sorted(k for k in reeval if k[0] == "full")
    uniform = sorted(k for k in reeval if k[0] == "uniform_drop")
    for ax, k in zip(axes, (2, 4)):
        for keys, variant in ((targeted, "full"), (uniform, "uniform_drop")):
            color, marker, label = STYLE[variant]
            xs = [mean_std([r["val_perplexity"] for r in reeval[key]]) for key in keys]
            ys = [mean_std([pruned_ppl(r, k) for r in reeval[key]]) for key in keys]
            ax.errorbar([m for m, _ in xs], [m for m, _ in ys], xerr=[s for _, s in xs],
                        yerr=[s for _, s in ys], color=color, marker=marker, ms=6, lw=1.6,
                        capsize=3, label=label, mec=SURFACE, mew=1)
            for key, (x, _), (y, _) in zip(keys, xs, ys):
                offset = DELTA_LABEL_OFFSETS.get((variant, key[1], k),
                                                 (5, 5) if variant == "full" else (5, -12))
                ax.annotate(f"{key[1]:g}", (x, y), xytext=offset, textcoords="offset points",
                            fontsize=8, color=MUTED)
        ax.set(xlabel="Unpruned val perplexity", ylabel=f"Val perplexity with {k} of 8 experts removed",
               title=f"{k} experts removed per layer")
        ax.title.set_color(INK)
        ax.title.set_fontsize(10)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "delta_tradeoff.png")


def fig_control(reeval: dict) -> None:
    fig, axes = new_figure(2, "Targeting matters: same drop rate, different experts made expendable",
                           "4 of 8 experts removed per layer, mask mode. Mean ± std over 3 seeds.")
    labels = [r.replace("_", "-") for r in RANKINGS]
    width = 0.38
    for ax, delta in zip(axes, (0.1, 0.5)):
        for i, variant in enumerate(("full", "uniform_drop")):
            color, _, label = STYLE[variant]
            stats = [mean_std([degradation(r, 4, ranking) for r in reeval[(variant, delta)]])
                     for ranking in RANKINGS]
            xs = [j + (i - 0.5) * (width + 0.02) for j in range(len(RANKINGS))]
            ax.bar(xs, [m for m, _ in stats], width, yerr=[s for _, s in stats], color=color,
                   label=label, capsize=3, error_kw={"ecolor": MUTED, "lw": 1})
        ax.set_xticks(range(len(RANKINGS)), labels)
        ax.set(ylabel="Increase in val perplexity (%)", title=f"Dropout strength {delta:g}")
        ax.title.set_color(INK)
        ax.title.set_fontsize(10)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "targeted_vs_uniform.png")


def fig_finetune(ft: dict, reeval: dict) -> None:
    fig, axes = new_figure(2, "Fine-tuning after pruning: how many tokens to recover",
                           "Mask mode, least-critical pruning, mean ± std over 3 seeds. Gray line: "
                           "AdaMoE trained with dropout 0.5, pruned, no fine-tuning.")
    budgets = [0, 10, 20, 40]
    for ax, k in zip(axes, (2, 4)):
        for variant in ("baseline", "full"):
            color, marker, label = STYLE[variant]
            stats = [mean_std(ft[(variant, k)][f"ppl@{b}M"]) for b in budgets]
            ax.errorbar(budgets, [m for m, _ in stats], yerr=[s for _, s in stats], color=color,
                        marker=marker, ms=6, lw=1.6, capsize=3, label=label, mec=SURFACE, mew=1)
        ref = st.mean(pruned_ppl(r, k) for r in reeval[("full", 0.5)])
        ax.axhline(ref, color=MUTED, lw=1.2, ls="--", label="AdaMoE, dropout 0.5, no fine-tuning")
        ax.set(xlabel="Fine-tuning tokens (millions)", ylabel="Val perplexity", xticks=budgets,
               title=f"{k} experts removed per layer")
        ax.title.set_color(INK)
        ax.title.set_fontsize(10)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "finetune_recovery.png")


def fig_criticality(layer: str = "layer_3") -> None:
    runs = (("adamoe_baseline_s42", "Standard MoE"), ("adamoe_full_s42", "AdaMoE, dropout 0.1"),
            ("adamoe_full_d0.5_s42", "AdaMoE, dropout 0.5"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    fig.suptitle(f"Expert criticality during training ({layer.replace('_', ' ')}, seed 42)",
                 x=0.01, y=1.04, ha="left", fontsize=12, color=INK, weight="bold")
    fig.text(0.01, 0.95, "Rows are experts, sorted by final criticality (top = most critical). "
             "Scores are min-max normalized within the layer at each step.",
             ha="left", fontsize=9, color=MUTED)
    for ax, (run, title) in zip(axes, runs):
        lines = (RESULTS / "logs" / run / "criticality_logs.jsonl").read_text().splitlines()
        entries = [json.loads(line) for line in lines]
        steps = [e["step"] for e in entries]
        crit = [e[layer]["criticality"] for e in entries]
        order = sorted(range(len(crit[-1])), key=lambda i: -crit[-1][i])
        grid = [[row[i] for row in crit] for i in order]
        im = ax.imshow(grid, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest",
                       extent=(steps[0], steps[-1], len(order) - 0.5, -0.5))
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("Optimizer step", color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_yticks(range(len(order)), [f"E{i}" for i in order])
    axes[0].set_ylabel("Expert", color=MUTED)
    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cbar.ax.tick_params(colors=MUTED, labelsize=8)
    cbar.set_label("Criticality", color=MUTED)
    save(fig, "criticality_evolution.png")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlelocation": "left"})
    runs, reeval, ft = load_group("runs"), load_group("reeval"), load_finetune()

    main_table(runs, reeval)
    ablation_table(reeval)
    delta_table(reeval)
    control_table(reeval)
    ranking_table(reeval)
    finetune_table(ft, reeval)
    stability_table()

    fig_pruning(reeval)
    fig_delta(reeval)
    fig_control(reeval)
    fig_finetune(ft, reeval)
    fig_criticality()


if __name__ == "__main__":
    main()

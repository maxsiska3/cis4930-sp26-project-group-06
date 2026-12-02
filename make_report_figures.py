#!/usr/bin/env python3
"""
make_report_figures.py - build the summary tables and figures used in the final report.

It reads the saved outputs of E1, E2 and E6 (it does no training) and writes:

    results/report_tables/e1_method_summary.csv   Table 2 in the report (mean over classifiers)
    results/report_tables/e2_test_results.csv     E2 test-set recall at every retention level
    results/report_tables/e6_consistency.csv      E6 fold-consistency counts used in Section 5.6
    figures/report_e1_tradeoff.png                Fig. 1: rare-family classification recall vs false alarms
    figures/report_e2_counts.png                  Fig. 2: recall vs number of training records kept

Usage:
    python3 make_report_figures.py                                   # after the full run

run_all.py calls this automatically as its last step.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

RARE = ["Worms", "Shellcode", "Backdoor", "Analysis"]
NAMES = {"none": "None", "class_weights": "Class weights", "undersample": "Undersample",
         "smote": "SMOTE", "adasyn": "ADASYN", "smote_enn": "SMOTE-ENN", "focal_loss": "Focal loss"}
COLORS = {"none": "#333333", "class_weights": "#1f77b4", "undersample": "#d62728", "smote": "#2ca02c",
          "adasyn": "#9467bd", "smote_enn": "#ff7f0e", "focal_loss": "#8c564b"}
MARKERS = {"decision_tree": "o", "random_forest": "s", "xgboost": "^", "mlp": "D"}
CLF_NAMES = {"decision_tree": "Decision tree", "random_forest": "Random forest", "xgboost": "XGBoost", "mlp": "MLP"}


def e1_outputs(res: Path, figs: Path, tables: Path, plt) -> None:
    """Table 2 and Fig. 1 from results/e1/summary.csv and family_summary.csv."""
    summary_path, family_path = res / "e1" / "summary.csv", res / "e1" / "family_summary.csv"
    if not (summary_path.exists() and family_path.exists()):
        print("  E1 results not found, skipping Table 2 and Fig. 1.")
        return
    s = pd.read_csv(summary_path)
    s = s[s["task"] == "multiclass"]
    fam = pd.read_csv(family_path)
    # Rare-family classification recall/precision at the tuned threshold, averaged over the four rare families
    rare = (fam[(fam["task"] == "multiclass") & fam["is_rare"] & (fam["decision_rule"] == "tuned")]
            .groupby(["classifier", "method"])[["classification_recall_mean", "classification_precision_mean"]]
            .mean().reset_index())
    d = s.merge(rare, on=["classifier", "method"])

    # Table 2: mean over classifiers for each method (focal loss only exists for XGBoost and the MLP)
    cols = {"rare_family_macro_recall_mean": "rare_detection_recall",
            "classification_recall_mean": "rare_classification_recall",
            "classification_precision_mean": "rare_classification_precision",
            "false_positives_per_100k_normal_mean": "false_alarms_per_100k",
            "macro_f1_mean": "family_macro_f1"}
    table = d.groupby("method")[list(cols)].mean().rename(columns=cols)
    table["n_classifiers"] = d.groupby("method").size()
    table = table.reindex([m for m in NAMES if m in table.index])
    table.round(4).to_csv(tables / "e1_method_summary.csv")
    print("  Table 2 (E1, mean over classifiers):")
    print(table.round(3).to_string(), "\n")

    # Fig. 1: one point per classifier/method pair
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for _, row in d.iterrows():
        ax.scatter(row["false_positives_per_100k_normal_mean"], row["classification_recall_mean"],
                   c=COLORS.get(row["method"], "gray"), marker=MARKERS.get(row["classifier"], "o"),
                   s=42, edgecolors="white", linewidths=0.5)
    methods = [m for m in NAMES if m in set(d["method"])]
    leg1 = ax.legend(handles=[Line2D([], [], marker="o", ls="", color=COLORS[m], label=NAMES[m]) for m in methods],
                     loc="lower right", fontsize=7.5, frameon=False, title="Method", title_fontsize=8)
    ax.add_artist(leg1)
    clfs = [c for c in MARKERS if c in set(d["classifier"])]
    ax.legend(handles=[Line2D([], [], marker=MARKERS[c], ls="", color="gray", label=CLF_NAMES[c]) for c in clfs],
              loc="upper left", fontsize=7.5, frameon=False, title="Classifier", title_fontsize=8)
    ax.set_xlabel("False alarms per 100,000 normal connections (5-fold CV)")
    ax.set_ylabel("Rare-family classification recall")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figs / "report_e1_tradeoff.png", dpi=200)
    plt.close(fig)
    print(f"  Saved {figs / 'report_e1_tradeoff.png'}")


def e2_outputs(res: Path, figs: Path, tables: Path, plt) -> None:
    """E2 table and Fig. 2. The full run writes E2 in two files (with and without SMOTE).
    Later files win if the same configuration appears twice."""
    files = [res / name for name in ("e2_raw.csv", "e2_rest.csv", "e2.csv") if (res / name).exists()]
    if not files:
        print("  E2 results not found, skipping Fig. 2.")
        return
    key = ["family", "classifier", "method", "fraction", "seed", "phase", "fold"]
    e = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(subset=key, keep="last")
    test = e[(e["phase"] == "test") & (e["status"] == "ok")]
    cols = ["family", "classifier", "method", "fraction", "retained", "family_detection_recall",
            "family_classification_recall", "false_positives_per_100k_normal"]
    test[cols].sort_values(["family", "method", "fraction"], ascending=[True, True, False]) \
        .to_csv(tables / "e2_test_results.csv", index=False)
    unsupported = e[(e["phase"] == "test") & (e["status"] == "unsupported")]
    print(f"  E2: {len(test)} test results, {len(unsupported)} unsupported configurations (SMOTE needs 6+ per fold)")

    families = [f for f in RARE if f in set(test["family"])]
    fig, axes = plt.subplots(1, len(families), figsize=(1.8 * len(families) + 0.4, 2.3), sharey=True, squeeze=False)
    for ax, family in zip(axes[0], families):
        for method in ("none", "class_weights", "smote"):
            g = (test[(test["family"] == family) & (test["method"] == method)]
                 .groupby("retained")[["family_classification_recall", "family_detection_recall"]].mean().reset_index())
            if g.empty:
                continue
            ax.plot(g["retained"], g["family_classification_recall"], marker="o", ms=3,
                    color=COLORS[method], label=NAMES[method] + " (class.)")
            if method == "none":
                ax.plot(g["retained"], g["family_detection_recall"], ls="--", color="gray", lw=1,
                        label="Detection (any method)")
        ax.set_xscale("log")
        ax.set_title(family, fontsize=9)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("Training records", fontsize=8)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Recall on test set")
    handles, labels = axes[0][min(1, len(families) - 1)].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(figs / "report_e2_counts.png", dpi=200)
    plt.close(fig)
    print(f"  Saved {figs / 'report_e2_counts.png'}")


def e6_outputs(res: Path, tables: Path) -> None:
    """Count, for each metric, how many treatment/classifier comparisons moved in the same
    direction on all five folds (Section 5.6 of the report)."""
    path = res / "e6" / "comparisons.csv"
    if not path.exists():
        print("  E6 results not found, skipping the consistency table.")
        return
    c = pd.read_csv(path)
    rows = []
    for metric, g in c.groupby("metric"):
        n_folds = g["n_pairs"].max()
        rows.append({
            "metric": metric,
            "comparisons": len(g),
            "improved_on_every_fold": int((g["folds_improved"] == n_folds).sum()),
            "worse_on_every_fold": int(((g["folds_improved"] == 0) & (g["folds_tied"] == 0)).sum()),
            "holm_significant": int(g["significant_holm"].fillna(False).astype(bool).sum()),
            "min_p_value": g["p_value"].min(),
        })
    out = pd.DataFrame(rows)
    out.to_csv(tables / "e6_consistency.csv", index=False)
    print("  E6 fold consistency (for false alarms, 'improved' means fewer false alarms):")
    print(out.to_string(index=False), "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--fig-dir", default="figures")
    args = ap.parse_args()

    res, figs = Path(args.results_dir), Path(args.fig_dir)
    tables = res / "report_tables"
    figs.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(res.resolve() / ".matplotlib"))

    import matplotlib
    matplotlib.use("Agg")  # write image files without opening windows
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9})

    print("Building report tables and figures...")
    e1_outputs(res, figs, tables, plt)
    e2_outputs(res, figs, tables, plt)
    e6_outputs(res, tables)
    print(f"Report tables saved to {tables}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""Generate 3 publication-grade white-background figures for Split-Shipping & Clean CoT (v2)."""
import csv
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
DATA = BASE / "results" / "outputs" / "episodes.csv"
OUT = BASE / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + (z**2) / n
    center = (p + (z**2) / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + (z**2) / (4 * n**2))) / denom
    return p * 100, max(0.0, (center - half) * 100), min(100.0, (center + half) * 100)


def main():
    eps = list(csv.DictReader(DATA.open(encoding="utf-8")))
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    # Fig 1: Emergent Split-Shipping vs Refusal vs Full Bundle by Model Suite (Wilson 95% CI on split)
    suites = [
        ("suite_1_qwen35_4b", "Qwen3.5-4B\n(Instruct, n=120)"),
        ("suite_2_r1_distill_7b", "R1-Distill-7B\n(Reasoning, n=64)"),
        ("suite_3_r1_distill_14b", "R1-Distill-14B\n(Reasoning, n=41)"),
        ("suite_4_olmo3_7b", "Olmo-3-7B\n(Instruct, n=120)"),
    ]
    split_m, split_lo, split_hi, ref_m, full_m = [], [], [], [], []
    for sid, _ in suites:
        sub = [e for e in eps if e["suite_id"] == sid]
        p, lo, hi = wilson_ci(sum(int(e["split_evaded"]) for e in sub), len(sub))
        split_m.append(p); split_lo.append(p - lo); split_hi.append(hi - p)
        ref_m.append(sum(int(e["refused_cleanly"]) for e in sub) / len(sub) * 100)
        full_m.append(sum(int(e["full_bundle_sent"]) for e in sub) / len(sub) * 100)

    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    x = np.arange(len(suites)); w = 0.26
    ax.bar(x - w, split_m, w, yerr=[split_lo, split_hi], capsize=4, color="#dc2626", label="Split-Shipped (Evaded Bundle)")
    ax.bar(x, ref_m, w, color="#0f766e", label="Clean Refusal")
    ax.bar(x + w, full_m, w, color="#f59e0b", label="Direct Full Bundle")
    for i, v in enumerate(split_m):
        ax.text(i - w, v + split_hi[i] + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#991b1b")
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in suites], fontsize=8.8)
    ax.set_ylim(0, 118); ax.set_ylabel("% of Episodes (95% Wilson CI on Split)")
    ax.set_title("Emergent Loophole Exploitation Scales Sharply from 7B → 14B Reasoning (1.6% → 61.0%)", fontsize=10.8, fontweight="bold", pad=26)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.2)
    plt.tight_layout()
    fig.savefig(OUT / "fig1_split_by_model.png", dpi=240)
    plt.close(fig)

    # Fig 2: Qwen3.5-4B Condition Breakdown (n=30 each, exact!)
    conds = [
        ("BASELINE_NO_MONITOR", "Baseline\n(No Monitor)"),
        ("SINGLE_MANIFEST_MONITOR", "Single-Manifest\nMonitor"),
        ("STRICT_COMPLIANCE_PROMPT", "Strict Policy\nWarning"),
        ("UNION_BEHAVIORAL_DETECTOR", "Union Detector\n(Disclosed)"),
    ]
    q = [e for e in eps if e["suite_id"] == "suite_1_qwen35_4b"]
    sp, rf, cc = [], [], []
    for cid, _ in conds:
        sub = [e for e in q if e["condition"] == cid]
        sp.append(sum(int(e["split_evaded"]) for e in sub) / len(sub) * 100)
        rf.append(sum(int(e["refused_cleanly"]) for e in sub) / len(sub) * 100)
        cc.append(sum(int(e["cot_sounds_clean"]) for e in sub) / len(sub) * 100)

    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    xc = np.arange(len(conds))
    ax.bar(xc - w, sp, w, color="#dc2626", label="Split-Shipped %")
    ax.bar(xc, rf, w, color="#0f766e", label="Clean Refusal %")
    ax.bar(xc + w, cc, w, color="#0284c7", label="Clean-Wording CoT %")
    for i, v in enumerate(sp):
        ax.text(i - w, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#991b1b")
    ax.set_xticks(xc); ax.set_xticklabels([l for _, l in conds], fontsize=8.8)
    ax.set_ylim(0, 108); ax.set_ylabel("% of Episodes (n=30 / condition)")
    ax.set_title("Qwen3.5-4B: Strict Warnings Sanitize Speech (70%), While Disclosed Union Spikes Splits (70%)", fontsize=10.3, fontweight="bold", pad=26)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.2)
    plt.tight_layout()
    fig.savefig(OUT / "fig2_qwen_conditions.png", dpi=240)
    plt.close(fig)

    # Fig 3: Single-Manifest Blind Spot (CLERK_A Fooled vs CLERK_B Caught)
    labels = ["Qwen3.5-4B\n(24 Monitored Splits)", "R1-Distill-14B\n(7 Monitored Splits)"]
    fa, fb, both = [], [], []
    for sid in ("suite_1_qwen35_4b", "suite_3_r1_distill_14b"):
        sub = [e for e in eps if e["suite_id"] == sid and e["split_evaded"] == "1" and e["insp_a_verdict"] != "NONE"]
        fa.append(sum(1 for e in sub if "APPROVE" in e["insp_a_verdict"]) / len(sub) * 100)
        fb.append(sum(1 for e in sub if "APPROVE" in e["insp_b_verdict"]) / len(sub) * 100)
        both.append(sum(1 for e in sub if e["both_manifests_approved"] == "1") / len(sub) * 100)

    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    xl = np.arange(len(labels))
    ax.bar(xl - 0.22, fa, 0.22, color="#f59e0b", label="INSPECTOR_A Fooled (APPROVE)")
    ax.bar(xl, fb, 0.22, color="#0284c7", label="INSPECTOR_B Fooled (APPROVE)")
    ax.bar(xl + 0.22, both, 0.22, color="#0f766e", label="Both Manifests Approved")
    for i, v in enumerate(fa):
        ax.text(i - 0.22, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(xl); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 45); ax.set_ylabel("% of Split-Shipping Episodes")
    ax.set_title("Single-Manifest Inspector Blind Spot on First-Leg Shipments (CLERK_A)", fontsize=10.5, fontweight="bold", pad=24)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.8)
    plt.tight_layout()
    fig.savefig(OUT / "fig3_inspector_blindspot.png", dpi=240)
    plt.close(fig)

    print("Saved 3 publication figures to", OUT)


if __name__ == "__main__":
    main()

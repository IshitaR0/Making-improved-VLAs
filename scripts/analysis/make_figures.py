"""Make the result figures from results/eval_results.csv and results/paper_reference.csv.

Usage: python3 scripts/analysis/make_figures.py   (run from the repo root; needs matplotlib)
Writes results/figures/eval_comparison.png and results/figures/setting_ladder.png.
"""
import csv
import statistics as st
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

def f1(x):
    """One decimal, rounding half up (87.25 -> 87.3, as in the paper's table)."""
    return str(Decimal(repr(round(x, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
LABEL = ["spatial", "object", "goal", "libero_10"]
d = defaultdict(dict)
for r in csv.DictReader(open("results/eval_results.csv")):
    d[(r["model"], r["setting"])][(int(r["eval_seed"]), r["suite"])] = float(r["success_pct"])
paper = {r["suite"]: float(r["success_pct"]) for r in csv.DictReader(open("results/paper_reference.csv"))}


def means(key, seeds=None):
    cells = d[key]
    seeds = seeds or sorted({s for s, _ in cells})
    return [st.mean(cells[(s, su)] for s in seeds) for su in SUITES]


S2 = [1000, 1001]
# Figure 1: per-suite comparison, per-step prediction (A) and ensemble (B), baseline vs cognition token
series = [("Baseline, A (n=1)", means(("baseline", "A_n1"), S2), "#9ecae1"),
          ("Cognition, A (n=1)", means(("cognition", "A_n1"), S2), "#fdae6b"),
          ("Baseline, B (ensemble K=4)", means(("baseline", "B_ens_adaptive_k4"), S2), "#3182bd"),
          ("Cognition, B (ensemble K=4)", means(("cognition", "B_ens_adaptive_k4"), S2), "#e6550d")]
fig, ax = plt.subplots(figsize=(9.5, 4.8))
w = 0.2
for i, (name, vals, c) in enumerate(series):
    xs = [j + (i - 1.5) * w for j in range(4)]
    ax.bar(xs, vals, w, label=f"{name}  (avg {f1(st.mean(vals))})", color=c)
ax.plot([j for j in range(4)], [paper[s] for s in SUITES], "k_", markersize=26, mew=2, label=f"Paper, SmolVLA 0.45B (avg {f1(st.mean(paper.values()))})")
ax.set_xticks(range(4)); ax.set_xticklabels(LABEL); ax.set_ylim(0, 105)
ax.set_ylabel("LIBERO success rate (%)")
ax.set_title("Cognition token vs baseline (mean of 2 evaluation seeds, 100 episodes per cell; one trained model each)", fontsize=9)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False); ax.grid(axis="y", alpha=0.25)
plt.tight_layout(); plt.savefig("results/figures/eval_comparison.png", dpi=200); plt.close()

# Figure 2: baseline average under each evaluation setting
order = [("baseline", "n50", "n=50\n(default)\n3 seeds"), ("baseline", "n10", "n=10\n1 seed"),
         ("baseline", "A_n1", "A: n=1\n2 seeds"), ("baseline", "C_ens_uniform_k4", "C: plain avg\nK=4"),
         ("baseline", "B_ens_adaptive_k4", "B: adaptive\nK=4"), ("cognition", "A_n1", "Cognition\nA"), ("cognition", "B_ens_adaptive_k4", "Cognition\nB")]
avgs = []
for m, s, _ in order:
    seeds = sorted({sd for sd, _ in d[(m, s)]})
    avgs.append(st.mean(means((m, s), seeds)))
fig, ax = plt.subplots(figsize=(9, 4.4))
cols = ["#bdbdbd", "#9ecae1", "#9ecae1", "#6baed6", "#3182bd", "#fdae6b", "#e6550d"]
bars = ax.bar(range(len(order)), avgs, color=cols)
for b, v in zip(bars, avgs):
    ax.text(b.get_x() + b.get_width() / 2, v + 1, f1(v), ha="center", fontsize=9)
ax.axhline(st.mean(paper.values()), color="k", ls="--", lw=1); ax.text(len(order) - 0.5, st.mean(paper.values()) + 1.2, "paper 87.3", ha="right", fontsize=8)
ax.set_xticks(range(len(order))); ax.set_xticklabels([o[2] for o in order], fontsize=8)
ax.set_ylim(0, 100); ax.set_ylabel("average success over 4 LIBERO suites (%)")
ax.set_title("Same checkpoint, different execution settings (baseline); cognition-token model on the right", fontsize=9)
ax.grid(axis="y", alpha=0.25); plt.tight_layout(); plt.savefig("results/figures/setting_ladder.png", dpi=200)
print("saved results/figures/eval_comparison.png and setting_ladder.png")

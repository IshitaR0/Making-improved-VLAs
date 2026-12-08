"""Summarise results/eval_results.csv into the tables used in the README and the report.

Usage: python3 scripts/analysis/summarize_results.py [results/eval_results.csv] [--md results/summary_tables.md]
Prints (and optionally writes as Markdown): per-suite means over evaluation seeds, the average over suites,
per-seed averages with their sample SD, and the cognition-minus-baseline gaps. Standard library only.
"""
import argparse
import csv
import statistics as st
from decimal import ROUND_HALF_UP, Decimal
from collections import defaultdict

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
SHORT = {"libero_spatial": "spatial", "libero_object": "object", "libero_goal": "goal", "libero_10": "libero_10"}


def r2(x):
    """Round half up to 2 decimals (Python's format rounds 86.625 down to 86.62; the report uses 86.63)."""
    return str(Decimal(repr(round(x, 6))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def load(path):
    d = defaultdict(dict)  # (model, setting) -> {(seed, suite): pct}
    for r in csv.DictReader(open(path)):
        d[(r["model"], r["setting"])][(int(r["eval_seed"]), r["suite"])] = float(r["success_pct"])
    return d


def stats(cells):
    seeds = sorted({s for s, _ in cells})
    per_suite = {su: st.mean(cells[(s, su)] for s in seeds) for su in SUITES}
    per_seed = {s: st.mean(cells[(s, su)] for su in SUITES) for s in seeds}
    avg = st.mean(per_suite.values())
    sd = st.stdev(per_seed.values()) if len(seeds) > 1 else float("nan")
    return seeds, per_suite, per_seed, avg, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="results/eval_results.csv")
    ap.add_argument("--md")
    a = ap.parse_args()
    d = load(a.csv)
    out = ["| Model | Setting | eval seeds | " + " | ".join(SHORT[s] for s in SUITES) + " | Average | SD of per-seed averages |",
           "|---|---|---|" + "---|" * (len(SUITES) + 2)]
    table = {}
    for key in sorted(d):
        seeds, ps, pseed, avg, sd = stats(d[key])
        table[key] = (ps, avg)
        out.append(f"| {key[0]} | {key[1]} | {','.join(map(str, seeds))} | "
                   + " | ".join(f"{ps[s]:.1f}" for s in SUITES) + f" | **{r2(avg)}** | "
                   + ("n/a" if sd != sd else r2(sd)) + " |")
    out += ["", "Cognition minus baseline (same setting, mean over the same evaluation seeds):", "",
            "| Setting | " + " | ".join(SHORT[s] for s in SUITES) + " | Average |", "|---|" + "---|" * (len(SUITES) + 1)]
    for setting in sorted({k[1] for k in d}):
        if ("baseline", setting) in d and ("cognition", setting) in d:
            seeds = sorted({s for s, _ in d[("cognition", setting)]})
            b = {su: st.mean(d[("baseline", setting)][(s, su)] for s in seeds) for su in SUITES}
            c = table[("cognition", setting)][0]
            out.append(f"| {setting} | " + " | ".join(f"{c[s]-b[s]:+.1f}" for s in SUITES)
                       + f" | **{r2(st.mean(c.values())-st.mean(b.values()))}** |")
    text = "\n".join(out)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")


if __name__ == "__main__":
    main()

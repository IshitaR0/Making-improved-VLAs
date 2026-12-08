"""Collect success rates from evaluation logs into CSV.

Usage: python3 collect_results.py <EVAL_ROOT> [--out results.csv]
Expects <EVAL_ROOT>/<arm>/seed<seed>/<suite>/log.txt (the layout written by scripts/eval/eval_arms.sbatch).
Reads the last overall-summary line of each log (the one that contains 'eval_s') and prints/writes
arm, eval_seed, suite, success_pct, n_episodes, done (whether a DONE marker exists). Standard library only.
"""
import argparse
import csv
import os
import re
import sys

PC = re.compile(r"'pc_success':\s*([0-9.]+)")
NE = re.compile(r"'n_episodes':\s*(\d+)")


def parse_log(path):
    last = None
    with open(path, errors="ignore") as f:
        for line in f:
            if "'eval_s'" in line and "'pc_success'" in line:
                last = line
    if last is None:
        return None
    pc, ne = PC.search(last), NE.search(last)
    return (round(float(pc.group(1)), 2), int(ne.group(1)) if ne else None) if pc else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = []
    for arm in sorted(os.listdir(a.root)):
        for sd in sorted(os.listdir(os.path.join(a.root, arm))):
            m = re.fullmatch(r"seed(\d+)", sd)
            if not m:
                continue
            for suite in sorted(os.listdir(os.path.join(a.root, arm, sd))):
                d = os.path.join(a.root, arm, sd, suite)
                lg = os.path.join(d, "log.txt")
                if not os.path.isfile(lg):
                    continue
                r = parse_log(lg)
                rows.append([arm, int(m.group(1)), suite, r[0] if r else "", r[1] if r else "",
                             os.path.exists(os.path.join(d, "DONE"))])
    w = csv.writer(open(a.out, "w", newline="") if a.out else sys.stdout)
    w.writerow(["arm", "eval_seed", "suite", "success_pct", "n_episodes", "done"])
    w.writerows(rows)


if __name__ == "__main__":
    main()

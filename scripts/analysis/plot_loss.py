"""Training-loss figure from two LeRobot training logs.

Usage: python3 scripts/analysis/plot_loss.py <baseline_log> <cognition_log> [out.png]   (needs numpy, matplotlib)
The log abbreviates step numbers (step:5K), so the x-axis is 200 x the log line number (log_freq=200);
the script prints the line counts (expect 500 for a 100K-step run). A different count means a partial log.
"""
import re
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter, ScalarFormatter  # noqa: E402

base_path, cog_path = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else "training_loss.png"
pat = re.compile(r"loss:([\d.]+) grdn:([\d.]+) lr:([\d.e+-]+)")


def load(path):
    rows = []
    for line in open(path, errors="ignore"):
        if " step:" in line:
            m = pat.search(line)
            if m:
                rows.append([float(x) for x in m.groups()])
    return np.array(rows)


def smooth(y, w=10):
    return np.convolve(y, np.ones(w) / w, mode="valid")


runs = [("Baseline", load(base_path), "tab:blue"), ("Cognition token", load(cog_path), "tab:orange")]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
W = 10
for name, d, c in runs:
    print(name, "log lines:", len(d), "(expect 500)")
    step = 200 * np.arange(1, len(d) + 1)
    ax[0].plot(step, d[:, 0], color=c, alpha=0.25, lw=0.8)
    ax[0].plot(step[W - 1:], smooth(d[:, 0], W), color=c, lw=2.2, label="%s (final %.3f)" % (name, d[-W:, 0].mean()))
    ax[1].plot(step, d[:, 2], color=c, lw=2, label=name)
ax[0].axvline(30000, ls="--", color="gray", lw=1)
ax[0].set_yscale("log"); ax[0].set_yticks([0.3, 0.4, 0.5, 0.7, 1.0, 1.5])
ax[0].yaxis.set_major_formatter(ScalarFormatter()); ax[0].yaxis.set_minor_formatter(NullFormatter())
ax[0].set(xlabel="training step", ylabel="training loss", title="Training loss (batch 32, 100K steps)")
ax[0].legend()
ax[1].axvline(30000, ls="--", color="gray", lw=1); ax[1].set_yscale("log")
ax[1].set(xlabel="training step", ylabel="learning rate", title="Learning rate (floor reached at 30K)")
ax[1].legend()
for a in ax:
    a.grid(alpha=0.25); a.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: "%dK" % (x / 1000)))
plt.tight_layout(); plt.savefig(out, dpi=200); print("saved", out)

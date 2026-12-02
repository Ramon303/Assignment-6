"""Median/p95/p99 with 95% bootstrap CI (requests resampled within each run) -> markdown + plot."""
import glob, os, re, csv
import numpy as np
from collections import defaultdict
from common import RESULTS

rng = np.random.default_rng(7)
B = 1000
runs = defaultdict(lambda: defaultdict(list))
for f in sorted(glob.glob(os.path.join(RESULTS, "raw", "flat_*_r*.csv"))):
    tag = re.match(r"flat_(.*)_r\d+\.csv", os.path.basename(f)).group(1)
    rows = list(csv.DictReader(open(f)))
    runs[tag]["e2e"].append(np.array([float(r["e2e_us"]) for r in rows]))
    runs[tag]["compute"].append(np.array([float(r["compute_us"]) for r in rows]))


def boot(rs, q):
    """Bootstrap: resample within each run, pool runs, take percentile."""
    est = np.empty(B)
    for k in range(B):
        est[k] = np.percentile(np.concatenate([r[rng.integers(0, len(r), len(r))] for r in rs]), q)
    return np.percentile(np.concatenate(rs), q), *np.percentile(est, [2.5, 97.5])


def key(t):
    m = re.match(r"(\w+)_t(\d+)_b(\d+)", t); return (m[1], int(m[2]), int(m[3]))


lines = ["| config | batch | metric | median us [95% CI] | p95 us [95% CI] | p99 us [95% CI] |", "|---|---|---|---|---|---|"]
summary = {}
for tag in sorted(runs, key=key):
    d, t, b = key(tag)
    for metric in ("e2e", "compute"):
        cells = []
        for q in (50, 95, 99):
            v, lo, hi = boot(runs[tag][metric], q)
            cells.append(f"{v:.1f} [{lo:.1f}, {hi:.1f}]")
            summary[(tag, metric, q)] = v
        lines.append(f"| {d} t={t} | {b} | {metric} | " + " | ".join(cells) + " |")
open(os.path.join(RESULTS, "flat_latency.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 4))
for tag in sorted(runs, key=key):
    d, t, b = key(tag)
    if b == 1: ax.hist(np.concatenate(runs[tag]["e2e"]), bins=80, alpha=.5, label=f"{d} t={t}", log=True)
ax.set_xlabel("batch-1 end-to-end latency (us)"); ax.set_ylabel("count"); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "flat_latency_b1.png"), dpi=120)

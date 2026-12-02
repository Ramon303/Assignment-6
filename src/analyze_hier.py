"""Hierarchy latency tables + S_system = L_flat / L_hier with 95% bootstrap CI (requests resampled within runs)."""
import glob, os, re, csv
import numpy as np
from collections import defaultdict
from common import RESULTS

rng = np.random.default_rng(11)
B = 1000
runs = defaultdict(lambda: defaultdict(list))  # (model, tag) -> metric -> [per-run arrays]
for f in sorted(glob.glob(os.path.join(RESULTS, "raw", "*_r[0-9].csv"))):
    m = re.match(r"(flat|hier)_(.*)_r\d+\.csv", os.path.basename(f))
    rows = list(csv.DictReader(open(f)))
    runs[(m[1], m[2])]["e2e"].append(np.array([float(r["e2e_us"]) for r in rows]))
    runs[(m[1], m[2])]["compute"].append(np.array([float(r["compute_us"]) for r in rows]))


def resample(rs):
    return np.concatenate([r[rng.integers(0, len(r), len(r))] for r in rs])


def key(t):
    m = re.match(r"(\w+)_t(\d+)_b(\d+)", t); return (m[1], int(m[2]), int(m[3]))


Q = (50, 95, 99)
lines = ["| config | batch | metric | median us [95% CI] | p95 us [95% CI] | p99 us [95% CI] |", "|---|---|---|---|---|---|"]
sp = ["| config | batch | S_system median [95% CI] | p95 [95% CI] | p99 [95% CI] | verdict (median) |", "|---|---|---|---|---|---|"]
for tag in sorted({t for m, t in runs if m == "hier"}, key=key):
    d, t, b = key(tag)
    for metric in ("e2e", "compute"):
        est = np.array([np.percentile(resample(runs[("hier", tag)][metric]), Q) for _ in range(B)])
        pt = np.percentile(np.concatenate(runs[("hier", tag)][metric]), Q)
        lo, hi = np.percentile(est, [2.5, 97.5], axis=0)
        lines.append(f"| {d} t={t} | {b} | {metric} | " + " | ".join(
            f"{pt[i]:.1f} [{lo[i]:.1f}, {hi[i]:.1f}]" for i in range(3)) + " |")
    if ("flat", tag) in runs:  # speedup: same device, batch, statistic, timing scope (e2e)
        fl, hi_ = runs[("flat", tag)]["e2e"], runs[("hier", tag)]["e2e"]
        r = np.array([np.percentile(resample(fl), Q) / np.percentile(resample(hi_), Q) for _ in range(B)])
        pt = np.percentile(np.concatenate(fl), Q) / np.percentile(np.concatenate(hi_), Q)
        lo, hi = np.percentile(r, [2.5, 97.5], axis=0)
        verdict = "hier faster" if lo[0] > 1 else "hier slower" if hi[0] < 1 else "no measurable change"
        sp.append(f"| {d} t={t} | {b} | " + " | ".join(f"{pt[i]:.2f} [{lo[i]:.2f}, {hi[i]:.2f}]" for i in range(3))
                  + f" | {verdict} |")
out = "\n".join(lines) + "\n\n" + "\n".join(sp) + "\n"
open(os.path.join(RESULTS, "hier_latency.md"), "w").write(out)
print(out)

"""Part 3 tables: S_backend, S_system, MPI scaling (SL, S, E), per-rank breakdown, kernel ablation.
All CIs: 95% bootstrap, requests resampled within each run, 1000 resamples. A ratio is "faster/slower" only if its CI excludes 1."""
import csv, glob, os, re
import numpy as np
from collections import defaultdict
from common import RESULTS

P3 = os.path.join(RESULTS, "p3")
rng = np.random.default_rng(5)
NB = 1000
runs = defaultdict(list)  # key -> [array of e2e us per run]
ranks = defaultdict(list)
for f in sorted(glob.glob(os.path.join(P3, "raw", "*_r[0-9].csv"))):
    b = os.path.basename(f)
    m = re.match(r"(flat|hier)_(custom|mpitorch|mpi)_(cpu|gpu)_t(\d+)_b(\d+)(?:_P(\d+))?_r\d+\.csv", b)
    if m:
        sysname, be, t, bs, p = m[2], m[3], int(m[4]), int(m[5]), int(m[6] or 1)
        key = (m[1], sysname, be, t, bs, p)
    else:
        m = re.match(r"(flat|hier)_(cpu|cuda)_t(\d+)_b(\d+)_r\d+\.csv", b)
        if not m: continue
        key = (m[1], "pytorch", "gpu" if m[2] == "cuda" else "cpu", int(m[3]), int(m[4]), 1)
    runs[key].append(np.array([float(r["e2e_us"]) for r in csv.DictReader(open(f))]))
for f in sorted(glob.glob(os.path.join(P3, "raw", "*_ranks.csv"))):
    m = re.match(r"hier_(mpitorch|mpi)_(cpu|gpu)_t(\d+)_b(\d+)_P(\d+)_r\d+_ranks\.csv", os.path.basename(f))
    ranks[(m[1], m[2], int(m[4]), int(m[5]))].append(np.array([[float(v) for v in r.values()] for r in csv.DictReader(open(f))]))


def stat_pct(q):
    return lambda rs: np.percentile(np.concatenate(rs), q)


def thr(rs):  # images per second over the measured sequence; B is set by caller through closure
    return None


def boot(rs_list, fn):
    """fn(list of pooled arrays one per input) -> scalar. Resamples requests within each run."""
    pt = fn(*[[r for r in rs] for rs in rs_list])
    est = np.empty(NB)
    for k in range(NB):
        est[k] = fn(*[[r[rng.integers(0, len(r), len(r))] for r in rs] for rs in rs_list])
    lo, hi = np.percentile(est, [2.5, 97.5])
    return pt, lo, hi


def fmt(t, d=2): return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"
def verdict(t): return "A faster" if t[1] > 1 else "A slower" if t[2] < 1 else "no measurable change"
PCT = {q: (lambda q=q: (lambda a, b: np.percentile(np.concatenate(a), q) / np.percentile(np.concatenate(b), q)))() for q in (50, 95, 99)}

out = []
# ---- S_backend: matched PyTorch / custom (same device, batch, statistic, timing scope = end to end)
out += ["## S_backend = L_matched PyTorch / L_custom  (e2e; >1 means custom is faster)", "",
        "| model | backend | threads | batch | median [95% CI] | p95 [95% CI] | p99 [95% CI] | verdict (median) |", "|---|---|---|---|---|---|---|---|"]
for (m, s, be, t, bs, p) in sorted(runs):
    if s != "custom" or ("pytorch" and (m, "pytorch", be, t, bs, 1) not in runs): continue
    c = [boot([runs[(m, "pytorch", be, t, bs, 1)], runs[(m, "custom", be, t, bs, 1)]], PCT[q]) for q in (50, 95, 99)]
    out.append(f"| {m} | {be} | {t} | {bs} | " + " | ".join(fmt(x) for x in c) + f" | {verdict(c[0]).replace('A', 'custom')} |")

# ---- S_system
out += ["", "## S_system = L_flat reference / L_hierarchy  (e2e; >1 means hierarchy is faster)", "",
        "| flat | hierarchy | backend | threads | batch | median [95% CI] | p95 [95% CI] | p99 [95% CI] | verdict (median) |", "|---|---|---|---|---|---|---|---|---|"]
for (m, s, be, t, bs, p) in sorted(runs):
    if m != "hier" or s not in ("pytorch", "custom"): continue
    for fs in ("pytorch", "custom"):
        if (("flat", fs, be, t, bs, 1) not in runs) or (fs == "custom" and s == "pytorch"): continue
        c = [boot([runs[("flat", fs, be, t, bs, 1)], runs[(m, s, be, t, bs, 1)]], PCT[q]) for q in (50, 95, 99)]
        out.append(f"| {fs} | {s} | {be} | {t} | {bs} | " + " | ".join(fmt(x) for x in c) + f" | {verdict(c[0]).replace('A', 'hierarchy')} |")

# ---- MPI scaling
out += ["", "## MPI scaling (1 thread per rank; P=1 = same binary, router and all specialists on rank 0)", "",
        "SL(P)=L(1)/L(P) on medians; S(P)=T(1)/T(P) throughput = images / total time of the sequential sequence; E=S/P.", "",
        "| system | backend | batch | P | median latency us [95% CI] | SL(P) [95% CI] | throughput img/s [95% CI] | S(P) [95% CI] | E(P) |", "|---|---|---|---|---|---|---|---|---|"]
for sysn in ("mpi", "mpitorch"):
    for be in ("cpu", "gpu"):
        for bs in (1, 256):
            base = runs.get(("hier", sysn, be, 1, bs, 1))
            if not base: continue
            for P in (1, 2, 4):
                k = ("hier", sysn, be, 1, bs, P)
                if k not in runs: continue
                med = boot([runs[k]], lambda a: np.percentile(np.concatenate(a), 50))
                sl = boot([base, runs[k]], PCT[50])
                T = lambda a, bs=bs: bs * sum(len(r) for r in a) / (sum(r.sum() for r in a) / 1e6)
                tt = boot([runs[k]], T)
                s_ = boot([runs[k], base], lambda a, b, bs=bs: T(a) / T(b))
                out.append(f"| {sysn} | {be} | {bs} | {P} | {fmt(med, 1)} | {fmt(sl)} | {fmt(tt, 0)} | {fmt(s_)} | {s_[0] / P:.2f} |")

# ---- S_backend for MPI
out += ["", "## MPI S_backend = L_mpi-PyTorch / L_mpi-custom (e2e median)", "", "| backend | batch | P | S_backend [95% CI] | verdict |", "|---|---|---|---|---|"]
for be in ("cpu", "gpu"):
    for bs in (1, 256):
        for P in (1, 2, 4):
            a, b = ("hier", "mpitorch", be, 1, bs, P), ("hier", "mpi", be, 1, bs, P)
            if a in runs and b in runs:
                c = boot([runs[a], runs[b]], PCT[50])
                out.append(f"| {be} | {bs} | {P} | {fmt(c)} | {verdict(c).replace('A', 'custom')} |")

# ---- per-rank time breakdown (mean over runs, microseconds per measured request)
out += ["", "## Per-rank time per request (us, mean over runs): exec / comm / idle", "",
        "| system | backend | batch | P | rank | exec | comm | idle |", "|---|---|---|---|---|---|---|---|"]
for (sysn, be, bs, P), arrs in sorted(ranks.items()):
    N = 1000 if bs == 1 else 100
    mean = np.mean(arrs, axis=0) / N
    for r in range(P):
        out.append(f"| {sysn} | {be} | {bs} | {P} | {r} | {mean[r, 1]:.1f} | {mean[r, 2]:.1f} | {mean[r, 3]:.1f} |")

# ---- kernel ablation
kp = os.path.join(P3, "kernel_ablation.csv")
if os.path.exists(kp):
    rows = list(csv.DictReader(open(kp)))
    names = {"0": "scalar (1 thread)", "1": "SIMD (1 thread)", "2": "OpenMP+SIMD"}
    out += ["", "## Dense-layer ablation (784->256, ReLU); median of 50 reps", "",
            "| B | variant | threads | median us | speedup vs scalar | GFLOP/s |", "|---|---|---|---|---|---|"]
    for B in ("1", "256"):
        sc = float([r for r in rows if r["B"] == B and r["variant"] == "0"][0]["median_us"])
        for r in rows:
            if r["B"] == B:
                out.append(f"| {B} | {names[r['variant']]} | {r['threads']} | {float(r['median_us']):.1f} | {sc / float(r['median_us']):.2f} | {float(r['gflops']):.1f} |")
open(os.path.join(P3, "results_p3.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))

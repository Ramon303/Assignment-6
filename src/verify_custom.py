"""Step 1: compare custom backends (CPU/GPU/MPI) against PyTorch references. Usage: verify_custom.py [verify_dir]"""
import json, os, sys
import numpy as np
from common import ROOT

EXP = os.path.join(ROOT, "export")
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "p3", "verify")
f32 = lambda p, *s: np.fromfile(p, "<f4").reshape(*s)
i32 = lambda p: np.fromfile(p, "<i4").astype(np.int64)
y = np.fromfile(os.path.join(EXP, "test_y.u8"), np.uint8).astype(np.int64)
ref_h = np.fromfile(os.path.join(EXP, "ref_hier_pred.i64"), "<i8")
ref_f = np.fromfile(os.path.join(EXP, "ref_flat_pred.i64"), "<i8")
NC = {"flat": 10, "router": 4, "spec_upper": 4, "spec_lower": 2, "spec_foot": 3}
# FP32 tolerance: summation order differs (SIMD lanes / GEMM tiles), so allow a few hundred ulp of accumulated error
ATOL, RTOL = 1e-4, 1e-3
rep, ok_all = {}, True


def cmp(a, b):
    ae = np.abs(a - b)
    return float(ae.max()), float((ae / (np.abs(b) + 1e-6)).max()), bool(np.allclose(a, b, atol=ATOL, rtol=RTOL))


for be in ("cpu", "gpu"):
    if not os.path.exists(os.path.join(D, f"{be}_logits_flat.f32")):
        continue
    r = {}
    for n, c in NC.items():
        r[f"logits_{n}"] = cmp(f32(os.path.join(D, f"{be}_logits_{n}.f32"), 256, c),
                               f32(os.path.join(EXP, f"ref_logits_{n}.f32"), 256, c))
    r["act1_flat"] = cmp(f32(os.path.join(D, f"{be}_act1_flat.f32"), 256, 256), f32(os.path.join(EXP, "ref_act1_flat.f32"), 256, 256))
    r["act1_upper(conv+relu+pool)"] = cmp(f32(os.path.join(D, f"{be}_act1_upper.f32"), 256, 16, 14, 14),
                                          f32(os.path.join(EXP, "ref_act1_upper.f32"), 256, 16, 14, 14))
    pf, pc, ps = (i32(os.path.join(D, f"{be}_{k}.i32")) for k in ("flat_pred", "hier_pred_chunked", "hier_pred_sorted"))
    r["pred_flat_mismatches_vs_pytorch"] = int((pf != ref_f).sum())
    r["pred_hier_chunked_mismatches_vs_pytorch"] = int((pc != ref_h).sum())
    r["pred_hier_sorted_homogeneous_batches_mismatches"] = int((ps != ref_h).sum())
    r["test_acc_flat"] = float((pf == y).mean()); r["test_acc_hier"] = float((pc == y).mean())
    rep[be] = r
    ok_all &= all(v[2] for k, v in r.items() if k.startswith(("logits", "act1")))
    ok_all &= all(v == 0 for k, v in r.items() if "mismatches" in k)

for fn in sorted(os.listdir(D)):
    if fn.startswith("mpi_") and fn.endswith("_hier_pred.i32"):
        p = i32(os.path.join(D, fn))
        rep[fn] = {"mismatches_vs_pytorch": int((p != ref_h).sum()), "n": int(len(p)), "test_acc": float((p == y).mean())}
        ok_all &= rep[fn]["mismatches_vs_pytorch"] == 0 and len(p) == 10000

print(json.dumps(rep, indent=1))
json.dump({"tolerance": {"atol": ATOL, "rtol": RTOL}, "results": rep, "all_pass": bool(ok_all)},
          open(os.path.join(D, "correctness.json"), "w"), indent=1)
print("ALL PASS" if ok_all else "FAILURES PRESENT")

"""One benchmark run (one fresh process) of the flat MLP. Writes per-request CSV.
usage: bench_flat.py --device cpu|cuda --threads T --batch B --rep R
"""
import argparse, csv, json, os, time
import numpy as np, torch
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu"); ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--batch", type=int, default=1); ap.add_argument("--rep", type=int, default=0)
ap.add_argument("--tf32", action="store_true"); ap.add_argument("--out", default=os.path.join(RESULTS, "raw")); ap.add_argument("--model", default="flat", choices=["flat", "hier"])
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.backends.cuda.matmul.allow_tf32 = a.tf32
torch.backends.cudnn.allow_tf32 = a.tf32
dev = torch.device(a.device)
WARM = 20
N = 1000 if a.batch == 1 else 100

_, _, xte, yte = load_raw()
nm = json.load(open(os.path.join(CKPT, "norm.json")))
mean, std = nm["mean"], nm["std"]
t0 = time.perf_counter()
if a.model == "flat":
    model = ReferenceMLP(); model.load_state_dict(torch.load(os.path.join(CKPT, "flat_mlp.pt")))
    model = model.to(dev).eval()
else:
    from hier import Hierarchy
    H = Hierarchy(dev)
load_s = time.perf_counter() - t0

# shared input sequence: fixed seed, identical for every config
rng = np.random.default_rng(123)
seq = rng.integers(0, len(xte), size=(WARM + N, a.batch))
if a.rep == 0 and a.batch == 1 and a.model == "flat":
    json.dump({"seed": 123, "indices": seq.ravel().tolist(),
               "route_class_freq": np.bincount(yte[seq.ravel()], minlength=10).tolist()},
              open(os.path.join(RESULTS, "bench_sequence_b1.json"), "w"))

cuda = dev.type == "cuda"
sync = torch.cuda.synchronize if cuda else (lambda: None)


@torch.inference_mode()
def request(xu8):
    """host uint8 (B,784) -> host labels; includes preprocessing and transfers."""
    x = torch.from_numpy(preprocess(xu8, mean, std)).to(dev)
    return model(x).argmax(1).cpu().numpy() if a.model == "flat" else H.predict(x)


@torch.inference_mode()
def compute_only(x):
    return model(x).argmax(1) if a.model == "flat" else H.predict(x)


# cold-start: first request, untimed in results
t0 = time.perf_counter(); request(xte[seq[0]]); cold = time.perf_counter() - t0

e2e, comp = [], []
xdev = torch.from_numpy(preprocess(xte[seq[0]], mean, std)).to(dev)
for i in range(WARM + N):
    xb = xte[seq[i]]
    t0 = time.perf_counter(); request(xb); t1 = time.perf_counter()
    if cuda:
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); compute_only(xdev); e.record(); e.synchronize()
        c = s.elapsed_time(e) * 1e3
    else:
        t2 = time.perf_counter(); compute_only(xdev); c = (time.perf_counter() - t2) * 1e6
    if i >= WARM:
        e2e.append((t1 - t0) * 1e6); comp.append(c)

tag = f"{a.device}_t{a.threads}_b{a.batch}{'_tf32' if a.tf32 else ''}"
out = os.path.join(a.out, f"{a.model}_{tag}_r{a.rep}.csv")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["req", "e2e_us", "compute_us"])
    for i, (x, c) in enumerate(zip(e2e, comp)): w.writerow([i, f"{x:.2f}", f"{c:.2f}"])
import psutil
mem = {"load_s": load_s, "cold_first_request_s": cold,
       "peak_rss_bytes_process": getattr(psutil.Process().memory_info(), "peak_wset", None) or __import__("resource").getrusage(0).ru_maxrss * 1024}
if cuda: mem["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
json.dump(mem, open(out[:-4] + "_mem.json", "w"))
print(a.model, tag, a.rep, f"median_e2e={np.median(e2e):.1f}us cold={cold*1e3:.1f}ms")

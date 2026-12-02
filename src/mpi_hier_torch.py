"""Matched PyTorch hierarchy under MPI (mpi4py): same models, checkpoints, routing, message protocol and timing as cpp/mpi_hier.cpp.
usage: mpirun -n P python3 mpi_hier_torch.py --backend cpu|cuda --threads T --batch B --rep R [--action verify]"""
import argparse, json, os, time
import numpy as np, torch
from mpi4py import MPI
from common import *
from hier import *

comm = MPI.COMM_WORLD
rank, P = comm.Get_rank(), comm.Get_size()
ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="cpu"); ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--batch", type=int, default=1); ap.add_argument("--rep", type=int, default=0)
ap.add_argument("--out", default=os.path.join(RESULTS, "p3", "raw")); ap.add_argument("--action", default="bench")
a = ap.parse_args()
TAG = 7
cfg = comm.bcast({"backend": a.backend, "threads": a.threads, "batch": a.batch} if rank == 0 else None, root=0)
owner = comm.bcast([0 if P == 1 else 1 + k % (P - 1) for k in range(3)] if rank == 0 else None, root=0)
torch.set_num_threads(cfg["threads"])
dev = torch.device("cuda" if cfg["backend"] == "cuda" else "cpu")
nm = json.load(open(os.path.join(CKPT, "norm.json")))
mean, std = nm["mean"], nm["std"]
_, _, xte, yte = load_raw()
H = Hierarchy(dev)  # every rank can load; only router (rank 0) and owned specialists are used
us = lambda a_, b_: (b_ - a_) * 1e6
exec_t = comm_t = idle_t = 0.0


@torch.inference_mode()
def worker():
    global exec_t, comm_t, idle_t
    st = MPI.Status()
    while True:
        t0 = time.perf_counter()
        comm.Probe(0, TAG, st)
        nbytes = st.Get_count(MPI.BYTE)
        buf = np.empty(nbytes, np.uint8)
        t1 = time.perf_counter()
        comm.Recv([buf, MPI.BYTE], source=0, tag=TAG)
        t2 = time.perf_counter()
        n, measure = (int(v) for v in buf[:8].view(np.int32))
        if measure:
            idle_t += us(t0, t1); comm_t += us(t1, t2)
        if n < 0:
            return
        if n == 0:
            continue
        ids = buf[8:8 + 4 * n].view(np.int32)
        grp = buf[8 + 4 * n:8 + 8 * n].view(np.int32)
        data = buf[8 + 8 * n:].reshape(n, 784)
        e0 = time.perf_counter()
        x = torch.from_numpy(preprocess(data, mean, std)).to(dev)
        out_ids, out_lab = [], []
        for k in range(3):
            idx = np.nonzero(grp == k)[0]
            if idx.size == 0:
                continue
            assert owner[k] == rank
            sub = x if idx.size == n else x[torch.from_numpy(idx).to(dev)]
            out_ids.append(ids[idx]); out_lab.append(H.lmap[k][H.spec[k](sub).argmax(1).cpu().numpy()])
        reply = np.concatenate([np.concatenate(out_ids), np.concatenate(out_lab)]).astype(np.int32)
        e1 = time.perf_counter()
        comm.Send([reply, MPI.INT], dest=0, tag=TAG)
        e2 = time.perf_counter()
        if measure:
            exec_t += us(e0, e1); comm_t += us(e1, e2)


@torch.inference_mode()
def request(u8, measure):
    """rank 0: host u8 (n,784) -> labels in input order."""
    global exec_t, comm_t, idle_t
    n = len(u8)
    if P == 1:
        return H.predict(torch.from_numpy(preprocess(u8, mean, std)).to(dev))
    a0 = time.perf_counter()
    x = torch.from_numpy(preprocess(u8, mean, std)).to(dev)
    g = H.route(x)
    a1 = time.perf_counter()
    out = np.full(n, GROUPS[3][1][0], np.int64)
    pick = {w: np.nonzero(np.isin(g, [k for k in range(3) if owner[k] == w]))[0] for w in range(1, P)}
    msgs, reqs = {}, []
    for w in range(1, P):  # header always sent, even if empty
        idx = pick[w]; m = len(idx)
        msg = np.empty(8 + m * 8 + m * 784, np.uint8)
        msg[:8].view(np.int32)[:] = (m, measure)
        msg[8:8 + 4 * m].view(np.int32)[:] = idx
        msg[8 + 4 * m:8 + 8 * m].view(np.int32)[:] = g[idx]
        msg[8 + 8 * m:] = u8[idx].ravel()
        msgs[w] = msg
        reqs.append(comm.Isend([msg, MPI.BYTE], dest=w, tag=TAG))
    a2 = time.perf_counter()
    seen = np.zeros(n, np.int32)
    for w in range(1, P):
        m = len(pick[w])
        if m == 0:
            continue
        rep = np.empty(2 * m, np.int32)
        comm.Recv([rep, MPI.INT], source=w, tag=TAG)
        out[rep[:m]] = rep[m:]; seen[rep[:m]] += 1
    MPI.Request.Waitall(reqs)
    a3 = time.perf_counter()
    assert (seen[g != 3] == 1).all(), "sample missing or duplicated"
    if measure:
        exec_t += us(a0, a1); comm_t += us(a1, a2); idle_t += us(a2, a3)
    return out


comm.Barrier()
tag = f"{a.backend if a.backend == 'cpu' else 'gpu'}_t{a.threads}_b{a.batch}_P{P}"
if rank != 0:
    worker()
else:
    os.makedirs(a.out, exist_ok=True)
    if a.action == "verify":
        chunks = [256, 1, 3, 7, 64, 100, 255, 2, 37, 128]
        pred = np.zeros(10000, np.int32); i = c = 0
        while i < 10000:
            n = min(chunks[c % 10], 10000 - i)
            pred[i:i + n] = request(xte[i:i + n], 0); i += n; c += 1
        pred.tofile(os.path.join(a.out, f"mpitorch_{tag}_hier_pred.i32"))
        print("mpi-torch", tag, "verify acc", (pred == yte).mean())
    else:
        B = a.batch; N = 1000 if B == 1 else 100
        seq = np.fromfile(os.path.join(ROOT, "export", f"seq_b{B}.i32"), "<i4").reshape(20 + N, B)
        lat = []
        for r in range(20 + N):
            u8 = np.ascontiguousarray(xte[seq[r]])
            measure = int(r >= 20)
            s = time.perf_counter(); request(u8, measure); e = time.perf_counter()
            if measure:
                lat.append(us(s, e))
        with open(os.path.join(a.out, f"hier_mpitorch_{tag}_r{a.rep}.csv"), "w") as f:
            f.write("req,e2e_us,compute_us,device_us\n")
            for i, v in enumerate(lat): f.write(f"{i},{v:.2f},{v:.2f},0\n")
        print("mpi-torch", tag, "r", a.rep, "median", np.median(lat))
    for w in range(1, P):
        comm.Send([np.array([-1, 0], np.int32), MPI.INT], dest=w, tag=TAG)
allm = comm.gather((exec_t, comm_t, idle_t), root=0)
if rank == 0 and a.action != "verify":
    with open(os.path.join(a.out, f"hier_mpitorch_{tag}_r{a.rep}_ranks.csv"), "w") as f:
        f.write("rank,exec_us,comm_us,idle_us\n")
        for r, (e, c, i) in enumerate(allm): f.write(f"{r},{e:.1f},{c:.1f},{i:.1f}\n")

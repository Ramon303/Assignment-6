"""Export frozen checkpoints, test data, benchmark sequences and PyTorch reference outputs for the C++ backends.
Weights: float32, state_dict order, concatenated (dense W[O][I], b[O]; conv W[Co][Ci][3][3], b[Co])."""
import json, os
import numpy as np, torch
from common import *
from hier import *

OUT = os.path.join(ROOT, "export")
os.makedirs(OUT, exist_ok=True)
_, _, xte, yte = load_raw()
nm = json.load(open(os.path.join(CKPT, "norm.json")))
mean, std = nm["mean"], nm["std"]

nets = {"flat": ReferenceMLP(), "router": Router(), "spec_upper": UpperCNN(),
        "spec_lower": make_specialist("spec_lower"), "spec_foot": make_specialist("spec_foot")}
for name, m in nets.items():
    ck = "flat_mlp" if name == "flat" else name
    m.load_state_dict(torch.load(os.path.join(CKPT, ck + ".pt"))); m.eval()
    np.concatenate([v.numpy().ravel() for v in m.state_dict().values()]).astype("<f4").tofile(
        os.path.join(OUT, name + ".bin"))
open(os.path.join(OUT, "meta.txt"), "w").write(f"{mean!r} {std!r}\n")
xte.astype(np.uint8).tofile(os.path.join(OUT, "test_x.u8"))
yte.astype(np.uint8).tofile(os.path.join(OUT, "test_y.u8"))

# same sequences as bench_flat.py (seed 123): (WARM+N) rows of B indices
for b in (1, 64, 256):
    n = 1000 if b == 1 else 100
    np.random.default_rng(123).integers(0, len(xte), size=(20 + n, b)).astype("<i4").tofile(
        os.path.join(OUT, f"seq_b{b}.i32"))

# PyTorch references on the first 256 test images (FP32, CPU)
K = 256
x = torch.from_numpy(preprocess(xte[:K], mean, std))
with torch.inference_mode():
    for name, m in nets.items():
        m(x).numpy().astype("<f4").tofile(os.path.join(OUT, f"ref_logits_{name}.f32"))
    nets["flat"].network[:3](x).numpy().astype("<f4").tofile(os.path.join(OUT, "ref_act1_flat.f32"))
    u = nets["spec_upper"]
    u.features[:3](x.view(-1, 1, 28, 28)).numpy().astype("<f4").tofile(os.path.join(OUT, "ref_act1_upper.f32"))
    X = torch.from_numpy(preprocess(xte, mean, std))
    H = Hierarchy(torch.device("cpu"))
    H.predict(X).astype("<i8").tofile(os.path.join(OUT, "ref_hier_pred.i64"))
    nets["flat"](X).argmax(1).numpy().astype("<i8").tofile(os.path.join(OUT, "ref_flat_pred.i64"))
print("exported to", OUT, {n: sum(p.numel() for p in m.parameters()) for n, m in nets.items()})

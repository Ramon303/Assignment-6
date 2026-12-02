"""Train router + specialists, select on validation, freeze, evaluate test once."""
import json, os
import numpy as np, torch
from torch import nn
from sklearn.metrics import f1_score, recall_score, confusion_matrix
from common import *
from hier import *

torch.manual_seed(SEED); np.random.seed(SEED)
xtr_all, ytr_all, xte, yte = load_raw()
tr, va = split_indices()
mean, std = norm_stats(xtr_all[tr])
Xtr = torch.tensor(preprocess(xtr_all[tr], mean, std)); ytr = ytr_all[tr].astype(np.int64)
Xva = torch.tensor(preprocess(xtr_all[va], mean, std)); yva = ytr_all[va].astype(np.int64)
Xte = torch.tensor(preprocess(xte, mean, std))


def fit(model, X, y, Xv, yv, epochs, name):
    X, y, Xv, yv = X, torch.tensor(y), Xv, torch.tensor(yv)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(SEED)
    best, state, curve = -1, None, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            opt.zero_grad(); nn.functional.cross_entropy(model(X[b]), y[b]).backward(); opt.step()
        sched.step(); model.eval()
        with torch.inference_mode():
            acc = (model(Xv).argmax(1) == yv).float().mean().item()
        curve.append(acc)
        if acc > best:
            best, state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state); model.eval()
    torch.save(state, os.path.join(CKPT, name + ".pt"))
    print(f"{name}: best val acc {best:.4f}")
    return best, curve


val_info = {}
router = Router()
val_info["router"] = fit(router, Xtr, CLASS2GROUP[ytr], Xva, CLASS2GROUP[yva], 20, "router")
for g, name in SPECIALISTS.items():
    cls = GROUPS[g][1]
    mt, mv = np.isin(ytr, cls), np.isin(yva, cls)
    val_info[name] = fit(make_specialist(name), Xtr[mt], CLASS2LOCAL[ytr[mt]], Xva[mv],
                         CLASS2LOCAL[yva[mv]], 30, name)

# ---- design frozen: single test evaluation ----
H = Hierarchy(torch.device("cpu"))
g_hat = H.route(Xte)
pred = H.predict(Xte, g_hat)
g_true = CLASS2GROUP[yte]
router_acc = float((g_hat == g_true).mean())
e2e_acc = float((pred == yte).mean())
assert e2e_acc <= router_acc + 1e-12, "end-to-end cannot exceed router accuracy"
assert ((pred == yte) <= (g_hat == g_true)).all()  # correct class implies correct route

oracle = {}
oracle_pred = np.zeros_like(yte)
for g, (gname, cls) in GROUPS.items():
    m = g_true == g
    oracle_pred[m] = H.predict(Xte[m], g_true[m])
    oracle[gname] = float((oracle_pred[m] == yte[m]).mean())

P = {"router": sum(p.numel() for p in H.router.parameters())}
for g, name in SPECIALISTS.items():
    P[name] = sum(p.numel() for p in H.spec[g].parameters())
q = np.bincount(g_hat, minlength=4) / len(g_hat)
Pg = [P[SPECIALISTS[g]] if g in SPECIALISTS else 0 for g in range(4)]
flat_params = json.load(open(os.path.join(RESULTS, "flat_accuracy.json")))["params"]
assert all(P[n] < flat_params for n in SPECIALISTS.values())
seq = np.random.default_rng(123).integers(0, len(xte), size=(1020, 1))[20:].ravel()
bench_routes = np.bincount(g_hat[seq], minlength=4)
sizes = {n: os.path.getsize(os.path.join(CKPT, n + ".pt")) for n in ["router", *SPECIALISTS.values()]}

res = {
    "test_acc": e2e_acc, "test_macro_f1": float(f1_score(yte, pred, average="macro")),
    "per_class_recall": dict(zip(CLASSES, recall_score(yte, pred, average=None).tolist())),
    "router_acc": router_acc,
    "router_confusion_matrix(rows=true,cols=pred)": confusion_matrix(g_true, g_hat).tolist(),
    "group_names": [GROUPS[g][0] for g in range(4)],
    "oracle_specialist_acc_true_routes": oracle,
    "oracle_end_to_end_acc": float((oracle_pred == yte).mean()),
    "params": {**P, "total": sum(P.values()), "flat": flat_params},
    "route_fraction_test_q": q.tolist(),
    "expected_active_params": float(P["router"] + (q * np.array(Pg)).sum()),
    "active_params_per_route": [P["router"] + Pg[g] for g in range(4)],
    "storage_bytes": {**sizes, "total": sum(sizes.values())},
    "bench_sequence_route_counts_b1": bench_routes.tolist(),
    "val": {k: v[0] for k, v in val_info.items()}, "val_curves": {k: v[1] for k, v in val_info.items()},
}
json.dump(res, open(os.path.join(RESULTS, "hier_accuracy.json"), "w"), indent=1)
print({k: v for k, v in res.items() if k != "val_curves"})

"""Train flat MLP, select on validation, freeze, then evaluate test once."""
import json, os
import numpy as np, torch
from torch import nn
from sklearn.metrics import f1_score, recall_score
from common import *

torch.manual_seed(SEED); np.random.seed(SEED)
xtr_all, ytr_all, xte, yte = load_raw()
tr, va = split_indices()
mean, std = norm_stats(xtr_all[tr])
Xtr = torch.tensor(preprocess(xtr_all[tr], mean, std)); Ytr = torch.tensor(ytr_all[tr].astype(np.int64))
Xva = torch.tensor(preprocess(xtr_all[va], mean, std)); Yva = torch.tensor(ytr_all[va].astype(np.int64))

model = ReferenceMLP()
opt = torch.optim.Adam(model.parameters(), 1e-3)
EPOCHS = 30
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
lossf = nn.CrossEntropyLoss()
g = torch.Generator().manual_seed(SEED)
best, best_state, curve = 0, None, []
for ep in range(EPOCHS):
    model.train()
    perm = torch.randperm(len(Xtr), generator=g)
    for i in range(0, len(perm), 128):
        b = perm[i:i + 128]
        opt.zero_grad(); lossf(model(Xtr[b]), Ytr[b]).backward(); opt.step()
    sched.step()
    model.eval()
    with torch.inference_mode():
        va_acc = (model(Xva).argmax(1) == Yva).float().mean().item()
    curve.append(va_acc)
    if va_acc > best:
        best, best_state = va_acc, {k: v.clone() for k, v in model.state_dict().items()}
    print(f"epoch {ep+1} val_acc {va_acc:.4f}")

os.makedirs(CKPT, exist_ok=True)
torch.save(best_state, os.path.join(CKPT, "flat_mlp.pt"))
json.dump({"mean": mean, "std": std}, open(os.path.join(CKPT, "norm.json"), "w"))

# design frozen -> single test evaluation
model.load_state_dict(best_state); model.eval()
with torch.inference_mode():
    pred = model(torch.tensor(preprocess(xte, mean, std))).argmax(1).numpy()
res = {
    "val_acc": best, "val_curve": curve,
    "test_acc": float((pred == yte).mean()),
    "test_macro_f1": float(f1_score(yte, pred, average="macro")),
    "per_class_recall": dict(zip(CLASSES, recall_score(yte, pred, average=None).tolist())),
    "params": sum(p.numel() for p in model.parameters()),
    "storage_bytes": os.path.getsize(os.path.join(CKPT, "flat_mlp.pt")),
}
json.dump(res, open(os.path.join(RESULTS, "flat_accuracy.json"), "w"), indent=1)
print({k: v for k, v in res.items() if k != "val_curve"})

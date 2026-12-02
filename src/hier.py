"""Hierarchy: router + specialists (PyTorch), group definitions, matched inference."""
import os
import numpy as np, torch
from torch import nn
from common import CKPT

# disjoint groups covering all ten classes; Bag is a singleton (no specialist)
GROUPS = {0: ("Upper-body", [0, 2, 4, 6]), 1: ("Lower/full-body", [1, 3]),
          2: ("Footwear", [5, 7, 9]), 3: ("Accessories", [8])}
SPECIALISTS = {0: "spec_upper", 1: "spec_lower", 2: "spec_foot"}
assert sorted(c for _, cl in GROUPS.values() for c in cl) == list(range(10))
CLASS2GROUP = np.zeros(10, np.int64)
for g, (_, cl) in GROUPS.items():
    CLASS2GROUP[cl] = g
CLASS2LOCAL = np.zeros(10, np.int64)
for g, (_, cl) in GROUPS.items():
    CLASS2LOCAL[cl] = np.arange(len(cl))


class Router(nn.Module):
    """Coarse 4-way MLP: groups are visually coarse and the router sits on every critical path."""
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, x):
        return self.network(x)


class UpperCNN(nn.Module):
    """T-shirt/Pullover/Coat/Shirt differ in fine texture/shape: needs spatial features."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, x):
        return self.head(self.features(x.view(-1, 1, 28, 28)))


class SmallMLP(nn.Module):
    def __init__(self, hidden, out):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, out))

    def forward(self, x):
        return self.network(x)


def make_specialist(name):
    return {"spec_upper": UpperCNN, "spec_lower": lambda: SmallMLP(32, 2),
            "spec_foot": lambda: SmallMLP(64, 3)}[name]()


class Hierarchy:
    """Matched PyTorch hierarchy: image-only routing, per-group subsets, label remap, original order."""

    def __init__(self, dev):
        self.dev = dev
        self.router = Router()
        self.router.load_state_dict(torch.load(os.path.join(CKPT, "router.pt")))
        self.router.to(dev).eval()
        self.spec, self.lmap = {}, {}
        for g, name in SPECIALISTS.items():
            m = make_specialist(name)
            m.load_state_dict(torch.load(os.path.join(CKPT, name + ".pt")))
            self.spec[g] = m.to(dev).eval()
            self.lmap[g] = np.array(GROUPS[g][1])

    @torch.inference_mode()
    def route(self, x):
        return self.router(x).argmax(1).cpu().numpy()

    @torch.inference_mode()
    def predict(self, x, g=None):
        """x: (B,784) on device -> host labels (B,). Empty groups are skipped."""
        if g is None:
            g = self.route(x)
        out = np.full(len(g), GROUPS[3][1][0], np.int64)  # singleton group: router decides
        for k, m in self.spec.items():
            idx = np.nonzero(g == k)[0]
            if idx.size == 0:
                continue
            sub = x if idx.size == len(g) else x[torch.from_numpy(idx).to(self.dev)]
            out[idx] = self.lmap[k][m(sub).argmax(1).cpu().numpy()]
        return out

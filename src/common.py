"""Shared data loading, split, preprocessing and model definition."""
import gzip, json, os
import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "fashion")
RESULTS = os.path.join(ROOT, "results")
CKPT = os.path.join(ROOT, "checkpoints")
SEED = 0
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def _idx(name, labels):
    with gzip.open(os.path.join(DATA, name), "rb") as f:
        buf = f.read()
    off = 8 if labels else 16
    a = np.frombuffer(buf, np.uint8, offset=off)
    return a if labels else a.reshape(-1, 784)


def load_raw():
    return (_idx("train-images-idx3-ubyte.gz", False), _idx("train-labels-idx1-ubyte.gz", True),
            _idx("t10k-images-idx3-ubyte.gz", False), _idx("t10k-labels-idx1-ubyte.gz", True))


def split_indices():
    """Stratified 50k/10k split of the official training set; saved for publication."""
    path = os.path.join(RESULTS, "split_indices.json")
    if os.path.exists(path):
        d = json.load(open(path))
        return np.array(d["train"]), np.array(d["val"])
    from sklearn.model_selection import train_test_split
    _, ytr, _, _ = load_raw()
    tr, va = train_test_split(np.arange(len(ytr)), test_size=10000, stratify=ytr, random_state=SEED)
    tr, va = np.sort(tr), np.sort(va)
    os.makedirs(RESULTS, exist_ok=True)
    json.dump({"seed": SEED, "train": tr.tolist(), "val": va.tolist()}, open(path, "w"))
    return tr, va


def norm_stats(xtr_u8):
    """Mean/std fitted on the 50k training images only (scalar, pixel/255 scale)."""
    x = xtr_u8.astype(np.float32) / 255.0
    return float(x.mean()), float(x.std())


def preprocess(x_u8, mean, std):
    """uint8 (B,784) -> normalized float32 (B,784)."""
    return (x_u8.astype(np.float32) / 255.0 - mean) / std


class ReferenceMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 10))

    def forward(self, x):
        return self.network(x)

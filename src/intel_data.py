"""Intel Image Classification -> numeric feature matrices.
Each 150x150 RGB photo is resized to SIZE x SIZE and flattened into a vector of
SIZE*SIZE*3 pixel intensities scaled to [0,1]. The result is cached as .npz."""
import os, numpy as np
from PIL import Image
from common import ROOT

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
DATA = os.path.join(ROOT, "datasets", "intel")

def _load_split(split_dir, size):
    X, y = [], []
    for label, cls in enumerate(CLASSES):
        folder = os.path.join(split_dir, cls)
        for fn in sorted(os.listdir(folder)):
            img = Image.open(os.path.join(folder, fn)).convert("RGB").resize((size, size), Image.BILINEAR)
            X.append(np.asarray(img, dtype=np.float32).ravel() / 255.0)
            y.append(label)
    return np.vstack(X), np.array(y)

def load_intel(size=32):
    cache = os.path.join(DATA, f"features_{size}.npz")
    if os.path.exists(cache):
        d = np.load(cache); return d["Xtr"], d["ytr"], d["Xte"], d["yte"]
    Xtr, ytr = _load_split(os.path.join(DATA, "seg_train", "seg_train"), size)
    Xte, yte = _load_split(os.path.join(DATA, "seg_test", "seg_test"), size)
    np.savez_compressed(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte

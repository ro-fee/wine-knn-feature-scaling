"""CPU-only. Run next to wine.data from UCI Wine."""

import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
import hashlib
import json
import sys

import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parent
path = root / "wine.data"
data = np.loadtxt(path, delimiter=",")
X = data[:, 1:]
y = data[:, 0].astype(int)
assert np.isfinite(data).all() and np.unique(X, axis=0).shape == X.shape
out = dict(
    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    versions=[sys.version.split()[0], np.__version__, sklearn.__version__],
    classes=np.bincount(y)[1:].tolist(),
    ranges=np.ptp(X, axis=0).tolist(),
)
models = [
    "majority",
    "raw",
    "raw_div1000",
    "scaled",
    "scaled_div1000",
    "pc2",
    "pc5",
    "pc13",
]
pred = {k: np.zeros_like(y) for k in models}
folds = np.zeros(len(X), int)
variance = []
pcraw = []
for no, (tr, te) in enumerate(
    StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1
):
    folds[te] = no
    Z = StandardScaler().fit(X[tr]).transform(X)
    U = X.copy()
    U[:, -1] /= 1000
    Z2 = StandardScaler().fit(U[tr]).transform(U)
    assert np.allclose(Z, Z2)
    pca = PCA(svd_solver="full").fit(Z[tr])
    T = pca.transform(Z)
    variance.append(pca.explained_variance_ratio_.cumsum())
    pcraw.append(PCA(svd_solver="full").fit(X[tr]).explained_variance_ratio_[0])
    pred["majority"][te] = np.bincount(y[tr]).argmax()
    for name, A in zip(models[1:], [X, U, Z, Z2, T[:, :2], T[:, :5], T]):
        pred[name][te] = (
            KNeighborsClassifier(n_neighbors=5, algorithm="brute")
            .fit(A[tr], y[tr])
            .predict(A[te])
        )
out["mean_variance"] = np.mean(variance, axis=0).tolist()
out["mean_raw_pc1"] = float(np.mean(pcraw))
for name, a in pred.items():
    out[name] = [
        int(sum(a == y)),
        round(float(f1_score(y, a, average="macro")), 5),
        confusion_matrix(y, a).tolist(),
    ]
for n, m in [
    ("raw", "scaled"),
    ("raw", "raw_div1000"),
    ("scaled", "scaled_div1000"),
    ("scaled", "pc13"),
    ("scaled", "pc2"),
]:
    a = pred[n]
    b = pred[m]
    out[n + "_" + m] = [
        int(sum(a != b)),
        int(sum((a != y) & (b == y))),
        int(sum((a == y) & (b != y))),
    ]
out["share"] = float(np.var(X, axis=0)[-1] / np.var(X, axis=0).sum())
out["example"] = {}
i = np.flatnonzero((pred["raw"] != y) & (pred["scaled"] == y))[0]
tr = np.where(folds != folds[i])[0]
for key, A in [("raw", X), ("scaled", StandardScaler().fit(X[tr]).transform(X))]:
    jj = tr[np.argsort(((A[tr] - A[i]) ** 2).sum(1))[:5]]
    out["example"][key] = [int(i + 1), int(y[i]), (jj + 1).tolist(), y[jj].tolist()]
np.savetxt(
    root / "wine_predictions.csv",
    np.column_stack([np.arange(1, len(y) + 1), y, folds, *pred.values()]),
    fmt="%d",
    delimiter=",",
    header="id,label,fold," + ",".join(models),
    comments="",
)
(root / "wine_results.json").write_text(json.dumps(out, indent=2), encoding="utf8")
print(out)

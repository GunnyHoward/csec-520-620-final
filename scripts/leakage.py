"""Architecture-leakage check: predict architecture from token counts (train on train, test on test).
High accuracy on normalised R2/R3 means the normalization still leaks the ISA. Chance = majority-class share.
Works on the memory-mapped prepared data: builds sparse count matrices directly from id arrays (no string tokens in RAM).
Usage: python scripts/leakage.py [--max-per-split 20000]
"""
import argparse, collections, sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcsd import data as D

ap = argparse.ArgumentParser(); ap.add_argument("--max-per-split", type=int, default=20000); a = ap.parse_args()
V = 5000


def counts(seqs, idx):
    """Sparse (n, V) bag-of-ids; ids >= V are folded into the last column."""
    rows, cols = [], []
    for r, i in enumerate(idx):
        ids = np.minimum(np.asarray(seqs.get(int(i))), V - 1)
        rows.append(np.full(len(ids), r, np.int32)); cols.append(ids.astype(np.int32))
    r, c = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(idx), V))


def sample(n, k):
    return np.arange(n) if n <= k else np.sort(np.random.default_rng(0).choice(n, k, replace=False))


for rep in ("r1", "r2", "r3"):
    (mtr, str_), (mte, ste) = D.load_split("train", rep), D.load_split("test", rep)
    itr, ite = sample(len(mtr), a.max_per_split), sample(len(mte), a.max_per_split)
    Xtr, Xte = counts(str_, itr), counts(ste, ite)
    Xtr = Xtr.multiply(1 / np.maximum(Xtr.sum(1), 1)).tocsr(); Xte = Xte.multiply(1 / np.maximum(Xte.sum(1), 1)).tocsr()   # length-normalise
    ytr, yte = [mtr[i]["arch"] for i in itr], [mte[i]["arch"] for i in ite]
    acc = LogisticRegression(max_iter=1000).fit(Xtr, ytr).score(Xte, yte)
    chance = max(collections.Counter(yte).values()) / len(yte)
    print(f"{rep}: accuracy={acc:.3f} chance={chance:.3f}  (n_train={len(itr)}, n_test={len(ite)})")

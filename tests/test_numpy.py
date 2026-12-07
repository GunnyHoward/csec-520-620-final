import sys; sys.path.insert(0, ".")
import numpy as np
from bcsd.evalcore import rank_queries, metrics, settings
from bcsd.stats import bootstrap_ci, paired_bootstrap

AX = dict(archs=["x64", "arm64"], compilers=["gcc", "clang"], opts=["O0", "O3"])


def make(n=300, d=16, noise=0.05, seed=0):
    rng = np.random.default_rng(seed); base = rng.normal(size=(n, d)); funcs, emb = [], []
    for g in range(n):
        for cfg in [("x64", "gcc", "O0"), ("x64", "gcc", "O3")]:
            funcs.append(dict(fid=len(funcs), gid=g, arch=cfg[0], compiler=cfg[1], opt=cfg[2]))
            emb.append(base[g] + rng.normal(scale=noise, size=d))
    e = np.array(emb); return funcs, e / np.linalg.norm(e, axis=1, keepdims=True)


def test_perfect_embeddings_rank_one():
    f, e = make(noise=0.0)
    r = rank_queries(f, e, AX, [32, 200], 1000)
    for P in (32, 200):
        assert metrics(list(r[P].values()))["recall1"] == 1.0


def test_random_embeddings_near_chance():
    f, e = make(noise=50.0)
    r = rank_queries(f, e, AX, [32], 1000)
    assert metrics(list(r[32].values()))["recall1"] < 0.2          # chance is 1/32


def test_pools_identical_across_calls():
    f, e = make(noise=1.0)
    assert rank_queries(f, e, AX, [32], 100) == rank_queries(f, e, AX, [32], 100)


def test_bootstrap_and_paired():
    x = np.r_[np.ones(80), np.zeros(20)]
    m, lo, hi = bootstrap_ci(x, 500); assert lo < m < hi and abs(m - 0.8) < 1e-9
    d = paired_bootstrap(x, np.zeros(100), 500); assert d["lo"] > 0.6


def test_settings_vary_one_axis():
    for name, q, t in settings(AX):
        assert sum(a != b for a, b in zip(q, t)) == 1

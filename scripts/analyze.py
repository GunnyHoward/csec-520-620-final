"""Aggregate eval JSONs into the main table and the paired H1 differences (bootstrap CIs over queries).
Usage: python scripts/analyze.py configs/default.yaml [--pool 10000]
Per-query recall is averaged over seeds first, so the bootstrap resamples queries (not seeds); seed spread is reported separately.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcsd.stats import bootstrap_ci, paired_bootstrap

ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--pool", default="10000")
ap.add_argument("--keys", default="r0,r1,r2,r3"); a = ap.parse_args()
cfg = yaml.safe_load(open(a.config)); B = cfg["eval"]["bootstrap"]; seeds = cfg["train"]["seeds"]
SETTINGS = ["cross_opt", "cross_comp", "cross_arch"]


def load(key):
    per_seed = []
    for s in seeds:
        f = Path("runs") / f"{key}_seed{s}" / "eval.json"
        if f.exists():
            d = json.load(open(f))["ranks"][a.pool]
            per_seed.append({tuple(map(str, k)): v for k, v in d})
    return per_seed


def per_query(per_seed, setting):
    """query -> mean over seeds of [rank==1]; also per-seed recall vectors for variance."""
    keys = sorted(k for k in per_seed[0] if k[0] == setting)
    hit = np.array([[float(ps[k] == 1) for k in keys] for ps in per_seed])
    return keys, hit.mean(0), hit.mean(1)       # queries, per-query mean over seeds, per-seed recall


table, pq = {}, {}
for key in a.keys.split(","):
    ps = load(key)
    if not ps: continue
    for st in SETTINGS:
        keys, v, seed_recall = per_query(ps, st)
        pq[(key, st)] = (keys, v)
        m, lo, hi = bootstrap_ci(v, B)
        table[(key, st)] = (m, lo, hi, float(seed_recall.std(ddof=1)) if len(seed_recall) > 1 else float("nan"), len(ps))
print(f"Recall@1, pool={a.pool}  (mean [95% CI over queries]; seed SD; n_seeds)")
for (key, st), (m, lo, hi, sd, n) in sorted(table.items()):
    print(f"{key:3s} {st:11s} {m:.3f} [{lo:.3f}, {hi:.3f}]  seedSD={sd:.3f}  seeds={n}")
print("\nPaired differences (H1): diff [95% CI], d_z")
for x, y in (("r2", "r1"), ("r3", "r2"), ("r1", "r0")):
    for st in SETTINGS:
        if (x, st) in pq and (y, st) in pq:
            (kx, vx), (ky, vy) = pq[(x, st)], pq[(y, st)]
            assert kx == ky, "query sets differ between conditions; coverage rule violated"
            r = paired_bootstrap(vx, vy, B)
            print(f"{x}-{y} {st:11s} {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]  d_z={r['d_z']:.2f}  n={r['n']}")

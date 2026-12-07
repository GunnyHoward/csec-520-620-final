"""Recall@1 on queries whose query AND true match fit in max_len R2 tokens (no truncation for either), and Recall@1 by
function-size bucket. Uses the eval.json files from evaluate.py (per-query ranks) and the prepared test split.
Usage: python scripts/truncation_analysis.py [--pool 4000] [--max_len 512] [--bins 128,256,512,1024]
Size = machine-code byte count of the query function (full, untruncated R0 length). Subset membership is decided by R2 length
and applied to every representation, so all four are scored on identical queries.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcsd import data as D

ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="4000"); ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--bins", default="128,256,512,1024"); ap.add_argument("--keys", default="r0,r1,r2,r3")
ap.add_argument("--prep", default="data/prepared"); ap.add_argument("--runs", default="runs"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="runs/truncation_analysis.json")
a = ap.parse_args()
SETTINGS = ["cross_opt", "cross_comp", "cross_arch"]
funcs, s0 = D.load_split("test", "r0", a.prep); _, s2 = D.load_split("test", "r2", a.prep)
len0, len2 = s0.lengths(), s2.lengths()
fid_of = {(f["gid"], f["arch"], f["compiler"], f["opt"]): f["fid"] for f in funcs}
edges = [int(x) for x in a.bins.split(",")]
labels = [f"0-{edges[0] - 1}"] + [f"{lo}-{hi - 1}" for lo, hi in zip(edges, edges[1:])] + [f"{edges[-1]}+"]

R = {}
for key in a.keys.split(","):
    f = Path(a.runs) / f"{key}_seed{a.seed}" / "eval.json"
    if not f.exists(): print("missing", f); continue
    R[key] = {tuple([k[0], tuple(k[1]), tuple(k[2]), k[3]]): r for k, r in json.load(open(f))["ranks"][a.pool]}
common = set.intersection(*[set(d) for d in R.values()])
qs = sorted(common, key=str)
info = []
for (st, qc, tc, g) in qs:
    qf, pf = fid_of[(g, *qc)], fid_of[(g, *tc)]
    info.append((st, bool(len2[qf] <= a.max_len and len2[pf] <= a.max_len), int(np.searchsorted(edges, len0[qf], side="right"))))
st_arr = np.array([i[0] for i in info]); short = np.array([i[1] for i in info]); bk = np.array([i[2] for i in info])
out = dict(n_queries=len(qs), n_short=int(short.sum()), short={}, bucket={}, bucket_labels=labels, bucket_n={})
print(f"queries (common to all reps): {len(qs)}; both ends <= {a.max_len} R2 tokens: {int(short.sum())} ({short.mean():.1%})")
for key, d in R.items():
    hit = np.array([d[q] == 1 for q in qs], float)
    out["short"][key] = {"all": float(hit[short].mean()) if short.any() else None}
    for st in SETTINGS:
        m = short & (st_arr == st)
        out["short"][key][st] = float(hit[m].mean()) if m.any() else None
    out["bucket"][key] = [float(hit[bk == b].mean()) if (bk == b).any() else None for b in range(len(labels))]
    out["short"][key]["rest_all"] = float(hit[~short].mean()) if (~short).any() else None
out["bucket_n"] = [int((bk == b).sum()) for b in range(len(labels))]
print("\nRecall@1 on the untruncated subset (and on the remaining truncated queries):")
for key in R:
    s = out["short"][key]; fmt = lambda v: "  n/a" if v is None else f"{v:.3f}"
    print(f"  {key}: all={fmt(s['all'])}  opt={fmt(s['cross_opt'])}  comp={fmt(s['cross_comp'])}  arch={fmt(s['cross_arch'])}  | rest={fmt(s['rest_all'])}")
print("\nRecall@1 by size bucket (bytes), pooled over settings:   n per bucket:", out["bucket_n"])
print("  bucket  " + "  ".join(f"{k:>6}" for k in R))
for b, lab in enumerate(labels):
    print(f"  {lab:>8}" + "  ".join(f"{(out['bucket'][k][b] if out['bucket'][k][b] is not None else float('nan')):6.3f}" for k in R))
print("\npgfplots coordinates (paste into the size figure):")
for key in R:
    print(f"  {key}: " + " ".join(f"({lab},{v:.3f})" for lab, v in zip(labels, out["bucket"][key]) if v is not None))
Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
print("\nwrote", a.out)
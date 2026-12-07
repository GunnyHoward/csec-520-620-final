"""Lift every binary in the manifest into data/lifted/*.jsonl.gz (one file per binary). Run on the cluster.
Usage: python scripts/lift_all.py configs/default.yaml [--workers N]
Manifest columns: path,project,program,compiler,opt,arch   (arch values must match eval.axes.archs)
"""
import argparse, csv, gzip, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcsd.extract import extract_binary, LiftCfg
from bcsd.vexnorm import NormCfg


def work(args):
    row, cfg = args
    out = Path(cfg["data"]["lifted_dir"]) / (Path(row["path"]).name + f".{row['arch']}.jsonl.gz")
    if out.exists():
        return row["path"], "skip", 0.0
    t = time.time()
    ncfg, lcfg = NormCfg(**cfg["norm"]), LiftCfg(cfg["lift"]["opt_level"], cfg["lift"]["max_inst"])
    n = 0
    with gzip.open(out, "wt") as f:
        for rec in extract_binary(row["path"], ncfg, lcfg):
            rec.update({k: row[k] for k in ("project", "program", "compiler", "opt", "arch")})
            f.write(json.dumps(rec) + "\n"); n += 1
    return row["path"], n, time.time() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    Path(cfg["data"]["lifted_dir"]).mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(cfg["data"]["manifest"])))
    with Pool(a.workers) as pool:
        for path, n, dt in pool.imap_unordered(work, [(r, cfg) for r in rows]):
            print(f"{path}: {n} functions, {dt:.1f}s", flush=True)   # use these timings for the Week-1 pilot report

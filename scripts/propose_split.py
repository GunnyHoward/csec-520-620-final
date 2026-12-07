"""Propose a project-level train/val/test split WITHOUT looking at any model results.
Weights each project by its number of DISTINCT function names (a cheap proxy for post-deduplication size: gnulib helpers
that appear in every coreutils program count once), measured on one reference build per program (symbol table only; fast).
Projects are ordered by a seeded hash (not by size or difficulty), then filled test -> val -> train until the target
fractions are reached. Pin projects with --pin name=split (e.g. the giant coreutils to train).
Usage: python scripts/propose_split.py configs/default.yaml [--test-frac 0.2 --val-frac 0.1 --seed 0 --pin coreutils=train]
Prints a YAML snippet to paste under `data:` in the config. Record the seed and the pins in the paper.
"""
import argparse, collections, csv, hashlib, sys
from pathlib import Path
import yaml
from elftools.elf.elffile import ELFFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcsd.extract import list_functions

ap = argparse.ArgumentParser(); ap.add_argument("config")
ap.add_argument("--test-frac", type=float, default=0.2); ap.add_argument("--val-frac", type=float, default=0.1)
ap.add_argument("--seed", default="0"); ap.add_argument("--pin", nargs="*", default=[])
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config)); ax = cfg["eval"]["axes"]
ref = (ax["archs"][0], ax["compilers"][0], ax["opts"][0])           # one reference build per program
rows = [r for r in csv.DictReader(open(cfg["data"]["manifest"])) if (r["arch"], r["compiler"], r["opt"]) == ref]
names, raw = collections.defaultdict(set), collections.Counter()
for r in rows:
    with open(r["path"], "rb") as f:
        fs = list_functions(ELFFile(f))
    raw[r["project"]] += len(fs); names[r["project"]].update(n for n, *_ in fs)
w = {p: len(n) for p, n in names.items()}; total = sum(w.values())
pins = dict(x.split("=") for x in a.pin)
split = {p: s for p, s in pins.items() if p in w}
order = sorted((p for p in w if p not in split), key=lambda p: hashlib.md5(f"{a.seed}|{p}".encode()).hexdigest())
acc = {"test": 0, "val": 0, "train": sum(w[p] for p in split if split[p] == "train")}
acc["test"] += sum(w[p] for p in split if split[p] == "test"); acc["val"] += sum(w[p] for p in split if split[p] == "val")
for p in order:
    s = "test" if acc["test"] < a.test_frac * total else "val" if acc["val"] < a.val_frac * total else "train"
    split[p] = s; acc[s] += w[p]
print(f"reference build: {ref}; {len(rows)} programs; {len(w)} projects; distinct function names (proxy): {total}; raw symbols: {sum(raw.values())}")
for s in ("train", "val", "test"):
    ps = sorted(p for p in split if split[p] == s)
    print(f"  {s:5s} {len(ps):3d} projects, ~{acc[s]:6d} distinct names ({acc[s]/total:5.1%}): " + ", ".join(f"{p}({w[p]})" for p in ps))
big = max((p for p in split if split[p] == "test"), key=lambda p: w[p], default=None)
if big and w[big] > 0.5 * max(acc["test"], 1):
    print(f"WARNING: {big} is {w[big]/acc['test']:.0%} of the test set; try another --seed or pin it elsewhere.")
print(f"\nPool-size check: the test set has about {acc['test']} distinct functions BEFORE min-size, dedup and group filters; "
      f"a 10,000-function pool needs more than that AFTER them. Expect to set eval.pool_sizes after prepare.py (see README).")
print("\n# --- paste under `data:` in the config ---")
for s in ("train", "val", "test"):
    print(f"  {s}_projects: [{', '.join(sorted(p for p in split if split[p] == s))}]")

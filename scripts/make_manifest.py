"""Select the experiment subset from a BinKit tree and write data/manifest.csv.
Selection is read from the config (data.select) so it is recorded with the experiment.
A (project, program) is kept ONLY if every selected (arch x compiler x opt) build exists, so every function can have
all the builds that the three evaluation settings need.
Usage: python scripts/make_manifest.py configs/default.yaml
"""
import collections, csv, hashlib, itertools, sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcsd import binkit

cfg = yaml.safe_load(open(sys.argv[1])); sel = cfg["data"]["select"]
ax = cfg["eval"]["axes"]; want = set(itertools.product(ax["archs"], ax["compilers"], ax["opts"]))
regex = sel.get("regex") or binkit.DEFAULT_REGEX
rows = [r for p in Path(sel["root"]).rglob("*") if p.is_file() and (r := binkit.parse(p, regex))]
rows = [r for r in rows if (r["arch"], r["compiler"], r["opt"]) in want]
if sel.get("projects"):
    rows = [r for r in rows if r["project"] in sel["projects"]]
by = collections.defaultdict(dict)
for r in rows:
    by[(r["project"], r["program"])].setdefault((r["arch"], r["compiler"], r["opt"]), r)
complete = {k: v for k, v in by.items() if set(v) == want}
print(f"{len(by)} (project, program) pairs match the filters; {len(complete)} have all {len(want)} builds")
# deterministic subsample of programs per project (hash, not RNG state, so it is reproducible)
cap, seed = sel.get("programs_per_project"), str(sel.get("seed", 0))
per = collections.defaultdict(list)
for (pr, prog) in complete:
    per[pr].append(prog)
out = []
for pr, progs in sorted(per.items()):
    progs.sort(key=lambda g: hashlib.md5(f"{seed}|{pr}|{g}".encode()).hexdigest())
    for g in (progs[:cap] if cap else progs):
        out += list(complete[(pr, g)].values())
Path(cfg["data"]["manifest"]).parent.mkdir(parents=True, exist_ok=True)
with open(cfg["data"]["manifest"], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["path", "project", "program", "compiler", "opt", "arch"], extrasaction="ignore")
    w.writeheader(); w.writerows(out)
print(f"wrote {len(out)} binaries from {len(per)} projects -> {cfg['data']['manifest']}")
for pr in sorted(per):
    print(f"  {pr:28s} {min(len(per[pr]), cap or 10**9)} programs of {len(per[pr])}")
print("Now assign projects to train/val/test in the config (decide BEFORE looking at results), then run lift_all.py.")

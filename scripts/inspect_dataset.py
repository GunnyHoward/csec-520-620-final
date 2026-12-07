"""Scan an extracted BinKit tree, parse filenames, and print what is available (Week-1 task).
Shows counts per project / arch / compiler / opt and lists filenames the parser could NOT read, so you can fix --regex.
Usage: python scripts/inspect_dataset.py data/binkit_raw [--regex '...']
"""
import argparse, collections, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcsd import binkit

ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--regex", default=binkit.DEFAULT_REGEX)
a = ap.parse_args()
files = [p for p in Path(a.root).rglob("*") if p.is_file()]
parsed, bad = [], []
for p in files:
    r = binkit.parse(p, a.regex)
    (parsed if r else bad).append(r or p)
print(f"{len(files)} files; parsed {len(parsed)}; unparsed {len(bad)}")
for p in bad[:15]:
    print("  UNPARSED:", p.relative_to(a.root))
if not parsed:
    sys.exit("Nothing parsed: look at the names above and pass --regex with groups pkg, compiler, arch, opt, program.")
for field in ("arch", "compiler", "opt"):
    print(f"\n{field}:", dict(collections.Counter(r[field] for r in parsed).most_common()))
progs = collections.defaultdict(set)
for r in parsed:
    progs[r["project"]].add(r["program"])
cfgs = collections.Counter(r["project"] for r in parsed)
print("\nproject: #programs, #binaries (all configs)")
for pr in sorted(progs):
    print(f"  {pr:28s} {len(progs[pr]):4d} programs  {cfgs[pr]:7d} binaries")

"""Validate the manifest against the actual ELF files before spending cluster time on lifting.
Checks: file exists, ELF machine matches the arch in the filename, .symtab present (symbols are needed for function
boundaries and labels), number of sized FUNC symbols. Prints a summary and exits non-zero on hard failures.
Usage: python scripts/check_dataset.py configs/default.yaml [--sample 200]
"""
import argparse, collections, csv, random, sys
from pathlib import Path
import yaml
from elftools.elf.elffile import ELFFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcsd import binkit
from bcsd.extract import list_functions

ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--sample", type=int, default=0)
a = ap.parse_args()
rows = list(csv.DictReader(open(yaml.safe_load(open(a.config))["data"]["manifest"])))
if a.sample:
    random.Random(0).shuffle(rows); rows = rows[:a.sample]
bad, nfun = collections.Counter(), collections.defaultdict(list)
for r in rows:
    try:
        with open(r["path"], "rb") as f:
            elf = ELFFile(f)
            if binkit.ELF_MACHINE.get(r["arch"]) != elf["e_machine"]:
                bad["arch_mismatch"] += 1; print("ARCH MISMATCH", r["path"], elf["e_machine"]); continue
            if elf.get_section_by_name(".symtab") is None:
                bad["stripped_no_symtab"] += 1; continue
            nfun[(r["arch"], r["opt"])].append(len(list_functions(elf)))
    except Exception as e:
        bad["unreadable"] += 1; print("UNREADABLE", r["path"], e)
print(f"checked {len(rows)} binaries; problems: {dict(bad) or 'none'}")
for k, v in sorted(nfun.items()):
    print(f"  {k}: median {sorted(v)[len(v)//2]} labelled functions/binary (min {min(v)}, max {max(v)})")
if bad["stripped_no_symtab"] or bad["arch_mismatch"] or bad["unreadable"]:
    sys.exit("Fix these before lifting: without .symtab there are no function boundaries or labels.")

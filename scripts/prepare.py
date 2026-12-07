"""Filter, split by project, deduplicate, build vocabularies and write compact memory-mapped arrays to data/prepared/.
Streams the lifted files in parallel; peak RAM is a few GB, not tens. Re-running with a different split is fast (scan is cached).
Usage: python scripts/prepare.py configs/default.yaml [--workers 8]
"""
import argparse, collections, json, os, sys
from pathlib import Path
import numpy as np, yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcsd import data as D


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); dc, lc, tc = cfg["data"], cfg["lift"], cfg["tokens"]
    out = Path("data/prepared"); out.mkdir(parents=True, exist_ok=True)
    files, metas, hashes = D.scan(dc["lifted_dir"], lc["min_instructions"], dc["dedup_perms"], a.workers, out)
    stats = collections.defaultdict(collections.Counter)
    kept = D.build_groups(metas, lc["min_instructions"], lc["exclude_indirect"], stats)
    splits = {"train": dc["train_projects"], "val": dc["val_projects"], "test": dc["test_projects"]}
    avail = collections.Counter(g[0] for g in kept)
    for sname, plist in splits.items():
        missing = [x for x in plist if x not in avail]
        if not plist or missing:
            print(f"[prepare] WARNING: {sname}_projects is {'EMPTY' if not plist else 'missing from the data: ' + str(missing)}")
    if not any(p in avail for pl in splits.values() for p in pl):
        sys.exit("[prepare] No kept function belongs to any project listed in data.train/val/test_projects.\n"
                 "  Projects that have kept functions (groups): " + ", ".join(f"{k}({v})" for k, v in sorted(avail.items())) +
                 "\n  Paste the output of scripts/propose_split.py under `data:` in the config you pass to prepare.py.")
    split_groups, dup_report = D.dedup_split(kept, hashes, splits, dc["dedup_threshold"], dc["dedup_perms"])
    meta_out, lookup = D.plan(split_groups, metas)
    print(f"[prepare] kept functions: " + ", ".join(f"{s}={len(r)}" for s, r in meta_out.items()), flush=True)
    vocabs = D.count_vocabs(files, lookup, a.workers, tc["vocab_cap"])
    lens = D.encode_all(files, lookup, vocabs, meta_out, a.workers, out)
    ml = tc["max_len"]
    report = dict(coverage={k: dict(v) for k, v in stats.items()}, dedup=dup_report,
                  n_function_builds={s: len(r) for s, r in meta_out.items()},
                  n_groups={s: len(g) for s, g in split_groups.items()},
                  truncation_rate={s: {k: float((lens[(s, k)] > ml).mean()) if len(lens[(s, k)]) else None for k in D.KEYS}
                                   for s in meta_out},
                  median_len_train={k: int(np.median(lens[("train", k)])) if len(lens[("train", k)]) else None for k in D.KEYS},
                  test_functions_per_config={})
    cfgc = collections.Counter((m["arch"], m["compiler"], m["opt"]) for m in meta_out.get("test", []))
    report["test_functions_per_config"] = {"|".join(k): v for k, v in cfgc.items()}
    json.dump(report, open(out / "report.json", "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

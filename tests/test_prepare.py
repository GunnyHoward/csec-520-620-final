"""End-to-end test of the streaming data path on synthetic lifted files (no angr/torch needed)."""
import gzip, json, random, subprocess, sys
from pathlib import Path
import numpy as np, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bcsd import data as D

CFGS = [(a, c, o) for a in ("x86_64", "arm_64") for c in ("gcc-8.2.0", "clang-8.0") for o in ("O0", "O3")]


def make_lifted(d, n_proj=4, n_prog=2, n_func=12, seed=0):
    rng = random.Random(seed); d.mkdir(parents=True, exist_ok=True)
    for p in range(n_proj):
        for g in range(n_prog):
            funcs = []
            for f in range(n_func):
                base = [f"op{rng.randrange(60)}" for _ in range(rng.randint(15, 80))]
                funcs.append((f"fn{p}_{g}_{f}", base, bytes(rng.randrange(256) for _ in range(rng.randint(40, 200)))))
            for (a, c, o) in CFGS:
                with gzip.open(d / f"proj{p}_{g}_{a}_{c}_{o}.jsonl.gz", "wt") as fh:
                    for i, (name, base, code) in enumerate(funcs):
                        sfx = [f"{a[:3]}{t}" for t in base[:3]] if a != "x86_64" else []
                        toks = base + sfx
                        rec = dict(name=name, addr=i, size=len(code), ok=not (p == 0 and g == 0 and i == 0 and o == "O3"),
                                   err=None, n_instr=len(base), n_indirect=0, n_blocks=2,
                                   r0=code.hex() if (i % 2) else [f"{b:02x}" for b in code],     # both formats
                                   r1=toks, r2=toks * 3, r3=["<BB>"] + toks * 3 + ["</BB>"], r3_addr=["<BB>"] + toks * 3,
                                   project=f"proj{p}", program=f"prog{g}", compiler=c, opt=o, arch=a)
                        fh.write(json.dumps(rec) + "\n")


def test_prepare_end_to_end(tmp_path):
    make_lifted(tmp_path / "data/lifted")
    cfg = yaml.safe_load(open(ROOT / "configs/default.yaml"))
    cfg["data"].update(lifted_dir=str(tmp_path / "data/lifted"), train_projects=["proj0", "proj1"], val_projects=["proj2"],
                       test_projects=["proj3"], dedup_perms=32)
    cfg["lift"]["min_instructions"] = 10
    yaml.safe_dump(cfg, open(tmp_path / "cfg.yaml", "w"))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/prepare.py"), str(tmp_path / "cfg.yaml"), "--workers", "2"],
                       cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    rep = json.load(open(tmp_path / "data/prepared/report.json"))
    assert rep["n_groups"]["train"] > 0 and rep["n_groups"]["test"] > 0
    prep = tmp_path / "data/prepared"
    for split in ("train", "test"):
        for key in D.KEYS:
            meta, seqs = D.load_split(split, key, prep)
            assert len(meta) == len(seqs) > 0
            assert all(len(seqs.get(i)) > 0 for i in range(len(seqs)))
    meta, s0 = D.load_split("train", "r0", prep)
    assert int(s0.get(0).min()) >= 2 and int(s0.get(0).max()) <= 257      # byte ids
    # coverage rule: the group with one failed build is excluded everywhere
    names = {m["name"] for s in ("train", "val", "test") for m in D.load_split(s, "r1", prep)[0]}
    assert "fn0_0_0" not in names
    # group integrity: every kept group has all 8 builds, none shared across splits
    for split in ("train", "test"):
        meta, _ = D.load_split(split, "r1", prep)
        g = {}
        for m in meta:
            g.setdefault(m["gid"], []).append((m["arch"], m["compiler"], m["opt"]))
        assert all(len(v) == len(set(v)) == 8 for v in g.values())
    # re-running reuses the scan cache
    r2 = subprocess.run([sys.executable, str(ROOT / "scripts/prepare.py"), str(tmp_path / "cfg.yaml"), "--workers", "2"],
                        cwd=tmp_path, capture_output=True, text=True)
    assert "cached scan" in r2.stdout


def test_old_and_new_r0_formats_agree():
    code = bytes(range(0, 50))
    assert (D._r0_ids(code.hex()) == D._r0_ids([f"{b:02x}" for b in code])).all()


def test_leakage_runs(tmp_path):
    test_prepare_end_to_end(tmp_path)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/leakage.py")], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "r2: accuracy=" in r.stdout

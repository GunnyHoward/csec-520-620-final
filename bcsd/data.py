"""Memory-lean data preparation.

Old design: every lifted record (five token lists of Python strings per function-build) was held in RAM -> tens of GB.
New design:
  pass A (parallel, streaming): per record keep only small metadata + a MinHash of R1; tokens are discarded immediately
  group / filter / split / dedup on that metadata only
  pass B (parallel): count tokens of the KEPT train functions -> vocabularies
  pass C (parallel): re-read only the kept records and encode them to uint16 id arrays
Prepared output is memory-mapped .npy files (flat id array + offsets per split and representation), ~2 bytes/token.
"""
import collections, gzip, hashlib, json, os, pickle
import multiprocessing as mp
from pathlib import Path

import numpy as np

try:                                   # optional, ~3x faster JSON parsing: pip install orjson
    import orjson
    _loads = orjson.loads
except ImportError:
    _loads = json.loads

REPRS = ["r0", "r1", "r2", "r3"]
KEYS = REPRS + ["r3_addr"]            # r3_addr = address-order R3 (ablation); shares R3's vocabulary
VOCAB_OF = {"r0": "r0", "r1": "r1", "r2": "r2", "r3": "r3", "r3_addr": "r3"}
PAD, UNK = 0, 1
META_KEYS = ["project", "program", "name", "arch", "compiler", "opt", "ok", "n_instr", "n_indirect"]


def lifted_files(lifted_dir):
    return sorted(Path(lifted_dir).glob("*.jsonl.gz"))


def _lines(path):
    with gzip.open(path, "rb") as f:
        for li, line in enumerate(f):
            yield li, line


# ---------------------------------------------------------------- encoding helpers
def _r0_ids(r0):
    """Raw bytes -> ids 2..257. Accepts the new hex-string format and the old list-of-hex-tokens format."""
    b = np.frombuffer(bytes.fromhex(r0), np.uint8) if isinstance(r0, str) else np.array([int(t, 16) for t in r0], np.uint8)
    return b.astype(np.uint16) + 2


def _ids(tokens, vocab):
    return np.fromiter((vocab.get(t, UNK) for t in tokens), np.uint16, len(tokens))


def encode_record(r, vocabs):
    out = {"r0": _r0_ids(r["r0"])}
    for k in ("r1", "r2", "r3"):
        out[k] = _ids(r[k], vocabs[k])
    if r.get("r3_addr") is not None:
        out["r3_addr"] = _ids(r["r3_addr"], vocabs["r3"])
    return out


def fixed_r0_vocab():
    v = {"<pad>": 0, "<unk>": 1}
    v.update({f"{b:02x}": b + 2 for b in range(256)})
    return v


# ---------------------------------------------------------------- pass A: scan
def _minhash_values(tokens, perms, k=3):
    from datasketch import MinHash
    m = MinHash(num_perm=perms)
    sh = [" ".join(tokens[i:i + k]).encode() for i in range(max(1, len(tokens) - k + 1))]
    if hasattr(m, "update_batch"):
        m.update_batch(sh)
    else:
        for s in sh:
            m.update(s)
    return m.hashvalues.copy()


def _rebuild_minhash(hv, perms):
    """Rebuild a MinHash from stored hash values. datasketch >= 2.0 requires the scheme explicitly; use the one that
    MinHash(num_perm=perms) produced them with (older versions have no scheme argument)."""
    from datasketch import MinHash
    scheme = getattr(MinHash(num_perm=perms), "scheme", None)
    return MinHash(num_perm=perms, hashvalues=hv, **({"scheme": scheme} if scheme else {}))


def _ds_version():
    import datasketch
    return getattr(datasketch, "__version__", "?")


def _scan_file(args):
    fi, path, min_instr, perms = args
    out = []
    for li, line in _lines(path):
        r = _loads(line)
        meta = {k: r.get(k) for k in META_KEYS}
        hv = _minhash_values(r["r1"], perms) if r.get("ok") and (r.get("n_instr") or 0) >= min_instr else None
        out.append((li, meta, hv))
    return fi, out


def scan(lifted_dir, min_instr, perms, workers, cache_dir):
    """Returns files, metas {(fi,li): meta}, hashes {(fi,li): uint64[perms]}. Cached: re-splitting is then instant."""
    files = lifted_files(lifted_dir)
    sig = hashlib.md5(repr([(f.name, f.stat().st_size, int(f.stat().st_mtime)) for f in files] + [min_instr, perms, _ds_version()]).encode()).hexdigest()
    cache = Path(cache_dir) / "_scan_cache.pkl"
    if cache.exists():
        c = pickle.load(open(cache, "rb"))
        if c["sig"] == sig:
            print("[prepare] using cached scan", flush=True)
            return files, c["metas"], c["hashes"]
    metas, hashes = {}, {}
    with mp.Pool(workers) as pool:
        for n, (fi, out) in enumerate(pool.imap_unordered(_scan_file, [(i, str(f), min_instr, perms) for i, f in enumerate(files)])):
            for li, meta, hv in out:
                metas[(fi, li)] = meta
                if hv is not None:
                    hashes[(fi, li)] = hv
            if n % 100 == 0:
                print(f"[prepare] scanned {n + 1}/{len(files)} files", flush=True)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(sig=sig, metas=metas, hashes=hashes), open(cache, "wb"))
    return files, metas, hashes


# ---------------------------------------------------------------- groups, filters, split, dedup (metadata only)
def build_groups(metas, min_instr, exclude_indirect, stats):
    """Group builds of the same (project, program, function name). Coverage rule and min-size are applied at GROUP level:
    a group survives only if every build lifted, passed the size filter, and (optionally) has no unresolved indirect jump.
    Groups with the same name twice in one build configuration are ambiguous and dropped."""
    groups = collections.defaultdict(list)
    for k, m in metas.items():
        groups[(m["project"], m["program"], m["name"])].append(k)
    kept = {}
    for gkey, ks in groups.items():
        ms = [metas[k] for k in ks]
        for m in ms:
            s = stats[m["arch"]]
            s["total"] += 1
            s["lift_fail"] += not m["ok"]
            s["indirect"] += bool(m["ok"] and (m["n_indirect"] or 0) > 0)
        cfgs = [(m["arch"], m["compiler"], m["opt"]) for m in ms]
        bad = any((not m["ok"]) or m["n_instr"] < min_instr or (exclude_indirect and m["n_indirect"] > 0) for m in ms)
        if len(ks) >= 2 and len(set(cfgs)) == len(cfgs) and not bad:
            kept[gkey] = sorted(ks, key=lambda k: (metas[k]["arch"], metas[k]["compiler"], metas[k]["opt"]))
        else:
            for m in ms:
                stats[m["arch"]]["excluded"] += 1
    return kept


def dedup_split(kept, hashes, split_projects, threshold, perms):
    """Project-level split first; then drop near-duplicates inside each split and val/test groups that near-duplicate a
    train group. Representative build = first by (arch, compiler, opt)."""
    from datasketch import MinHashLSH
    split_of = {p: s for s, ps in split_projects.items() for p in ps}
    by_split = {s: {} for s in split_projects}
    for gkey, ks in kept.items():
        s = split_of.get(gkey[0])
        if s:
            by_split[s][gkey] = ks
    train_lsh = MinHashLSH(threshold=threshold, num_perm=perms)
    out, report = {}, {}
    for s in ["train"] + [x for x in by_split if x != "train"]:
        lsh = train_lsh if s == "train" else MinHashLSH(threshold=threshold, num_perm=perms)
        res, d_in, d_cross = {}, 0, 0
        for gkey in sorted(by_split[s]):
            ks = by_split[s][gkey]
            mh = _rebuild_minhash(hashes[ks[0]], perms)
            if s != "train" and train_lsh.query(mh):
                d_cross += 1; continue
            if lsh.query(mh):
                d_in += 1; continue
            lsh.insert("::".join(gkey), mh)
            res[gkey] = ks
        out[s] = res
        report[s] = dict(before=len(by_split[s]), after=len(res), dup_within=d_in, dup_vs_train=d_cross)
    return out, report


def plan(split_groups, metas):
    """Assign function ids and group ids; return per-split meta lists and a per-file lookup {fi: {li: (split, fid)}}."""
    meta_out, lookup = {}, collections.defaultdict(dict)
    for s, groups in split_groups.items():
        rows, gid = [], 0
        for gkey in sorted(groups):
            for k in groups[gkey]:
                m = metas[k]
                lookup[k[0]][k[1]] = (s, len(rows))
                rows.append(dict(fid=len(rows), gid=gid, project=m["project"], program=m["program"], name=m["name"],
                                 arch=m["arch"], compiler=m["compiler"], opt=m["opt"], n_instr=m["n_instr"]))
            gid += 1
        meta_out[s] = rows
    return meta_out, lookup


# ---------------------------------------------------------------- pass B (vocab counts) and C (encode)
_VOCABS = None


def _init_vocabs(v):
    global _VOCABS
    _VOCABS = v


def _count_file(args):
    path, wanted = args                       # wanted: {li: ...} train records only
    c = {k: collections.Counter() for k in ("r1", "r2", "r3")}
    for li, line in _lines(path):
        if li in wanted:
            r = _loads(line)
            for k in c:
                c[k].update(r[k])
    return c


def _encode_file(args):
    path, wanted = args                       # wanted: {li: (split, fid)}
    out = []
    for li, line in _lines(path):
        if li in wanted:
            s, fid = wanted[li]
            out.append((s, fid, encode_record(_loads(line), _VOCABS)))
    return out


def count_vocabs(files, lookup, workers, cap):
    tot = {k: collections.Counter() for k in ("r1", "r2", "r3")}
    tasks = [(str(files[fi]), {li: v for li, v in w.items() if v[0] == "train"}) for fi, w in lookup.items()]
    tasks = [t for t in tasks if t[1]]
    with mp.Pool(workers) as pool:
        for c in pool.imap_unordered(_count_file, tasks):
            for k in tot:
                tot[k].update(c[k])
    vocabs = {"r0": fixed_r0_vocab()}
    for k, c in tot.items():
        top = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:cap - 2]      # deterministic tie-break
        vocabs[k] = {"<pad>": 0, "<unk>": 1, **{t: i + 2 for i, (t, _) in enumerate(top)}}
    return vocabs


def encode_all(files, lookup, vocabs, meta_out, workers, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    slots = {s: {k: [None] * len(rows) for k in KEYS} for s, rows in meta_out.items()}
    tasks = [(str(files[fi]), w) for fi, w in lookup.items()]
    with mp.Pool(workers, initializer=_init_vocabs, initargs=(vocabs,)) as pool:
        for n, res in enumerate(pool.imap_unordered(_encode_file, tasks)):
            for s, fid, arrs in res:
                for k, a in arrs.items():
                    slots[s][k][fid] = a
            if n % 100 == 0:
                print(f"[prepare] encoded {n + 1}/{len(tasks)} files", flush=True)
    lens = {}
    for s in meta_out:
        pickle.dump(meta_out[s], open(out_dir / f"{s}_meta.pkl", "wb"))
        for k in KEYS:
            arrs = [a if a is not None else np.zeros(0, np.uint16) for a in slots[s][k]]
            off = np.zeros(len(arrs) + 1, np.int64); off[1:] = np.cumsum([len(a) for a in arrs])
            np.save(out_dir / f"{s}_{k}_data.npy", np.concatenate(arrs) if arrs else np.zeros(0, np.uint16))
            np.save(out_dir / f"{s}_{k}_off.npy", off)
            lens[(s, k)] = np.diff(off)
            slots[s][k] = None                 # free memory as we go
    pickle.dump(vocabs, open(out_dir / "vocabs.pkl", "wb"))
    return lens


# ---------------------------------------------------------------- loading prepared data (used by train / eval / leakage)
class Seqs:
    """Memory-mapped flat id array + offsets. get(i, max_len, truncation) -> np.ndarray view (no copy)."""
    def __init__(self, data, off):
        self.data, self.off = data, off

    def __len__(self):
        return len(self.off) - 1

    def get(self, i, max_len=None, truncation="head"):
        a = self.data[self.off[i]:self.off[i + 1]]
        if max_len is not None and len(a) > max_len:
            a = a[:max_len] if truncation == "head" else a[-max_len:]
        return a

    def lengths(self):
        return np.diff(self.off)


def load_split(split, key, prep_dir="data/prepared"):
    p = Path(prep_dir)
    meta = pickle.load(open(p / f"{split}_meta.pkl", "rb"))
    return meta, Seqs(np.load(p / f"{split}_{key}_data.npy", mmap_mode="r"), np.load(p / f"{split}_{key}_off.npy"))


def load_vocab(rep, prep_dir="data/prepared"):
    return pickle.load(open(Path(prep_dir) / "vocabs.pkl", "rb"))[VOCAB_OF[rep]]


def pad_batch(seqs):
    L = max(len(s) for s in seqs)
    a = np.zeros((len(seqs), L), np.int64)
    for i, s in enumerate(seqs):
        a[i, :len(s)] = s
    return a

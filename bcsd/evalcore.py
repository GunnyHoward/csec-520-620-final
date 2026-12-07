"""Pool-based ranking evaluation (numpy only). Pools are deterministic and identical across conditions/seeds."""
import itertools, zlib
import numpy as np


def settings(axes):
    """(setting, query_cfg, pool_cfg) with cfg = (arch, compiler, opt). Each setting varies one axis."""
    A, C, O = axes["archs"], axes["compilers"], axes["opts"]
    out = []
    for a, c in itertools.product(A, C):
        out.append(("cross_opt", (a, c, O[0]), (a, c, O[1])))
    for a, o in itertools.product(A, O):
        out.append(("cross_comp", (a, C[0], o), (a, C[1], o)))
    for c, o in itertools.product(C, O):
        out.append(("cross_arch", (A[0], c, o), (A[1], c, o)))
    return out


def _seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


def rank_queries(funcs, emb, axes, pool_sizes, max_queries):
    """Returns {pool_size: {query_key: rank}} (rank 1 = best). `emb` is L2-normalised, row i <-> funcs[i]."""
    by_cfg = {}
    for f in funcs:
        by_cfg.setdefault((f["arch"], f["compiler"], f["opt"]), []).append(f["fid"])
    res = {P: {} for P in pool_sizes}
    for name, qc, tc in settings(axes):
        if qc not in by_cfg or tc not in by_cfg:
            continue
        q_ids, t_ids = np.array(by_cfg[qc]), np.array(by_cfg[tc])
        t_gid = np.array([funcs[i]["gid"] for i in t_ids])
        pos_of = {g: j for j, g in enumerate(t_gid)}
        queries = [i for i in q_ids if funcs[i]["gid"] in pos_of]
        queries.sort(key=lambda i: _seed(name, qc, tc, funcs[i]["gid"]))
        queries = queries[:max_queries]
        if not queries:
            continue
        sims = emb[queries] @ emb[t_ids].T
        for r, qi in enumerate(queries):
            g = funcs[qi]["gid"]; pj = pos_of[g]
            rng = np.random.default_rng(_seed(name, qc, tc, g))
            others = np.delete(np.arange(len(t_ids)), pj)
            order = rng.permutation(others)           # one fixed permutation; pool of size P uses its first P-1
            for P in pool_sizes:
                cand = order[: P - 1]
                res[P][(name, qc, tc, g)] = 1 + int((sims[r, cand] > sims[r, pj]).sum())
    return res


def metrics(ranks):
    r = np.asarray(ranks)
    return dict(recall1=float((r == 1).mean()), mrr=float((1.0 / r).mean()), recall10=float((r <= 10).mean()), n=int(len(r)))

"""Embed the test split with a trained model and write per-query ranks (so paired stats are possible later).
Usage: python scripts/evaluate.py configs/default.yaml --repr r2 --seed 0
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcsd import data as D
from bcsd.evalcore import rank_queries, metrics
from bcsd.model import Encoder
from bcsd.device import get_device


@torch.no_grad()
def embed(model, seqs, L, truncation, dev, bs=128):
    n = len(seqs); order = np.argsort(np.minimum(seqs.lengths(), L)); out = np.zeros((n, model.norm.normalized_shape[0]), np.float32)
    for i in range(0, n, bs):
        idx = order[i:i + bs]                                # length-sorted batches keep padding small
        x = torch.from_numpy(D.pad_batch([seqs.get(int(j), L, truncation) for j in idx])).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            out[idx] = model(x).float().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--repr", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--rep_key", default=None, help="must match training, e.g. r3_addr")
    ap.add_argument("--max_len", type=int, default=None, help="must match training (length-matched ablation)")
    ap.add_argument("--tag", default=""); ap.add_argument("--allow_cpu", action="store_true"); a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); tc, m, ec = cfg["tokens"], cfg["model"], cfg["eval"]
    dev = get_device(a.allow_cpu)
    prep = Path("data/prepared"); key = a.rep_key or a.repr
    funcs, seqs = D.load_split("test", key, prep); vocab = D.load_vocab(a.repr, prep)
    run = Path("runs") / f"{key}{a.tag}_seed{a.seed}"
    model = Encoder(len(vocab), m["d_model"], m["heads"], m["ffn"], m["layers"], tc["max_len"]).to(dev)
    model.load_state_dict(torch.load(run / "model.pt", map_location=dev)); model.eval()
    L = a.max_len or tc["max_len"]
    emb = embed(model, seqs, L, tc["truncation"], dev)
    ranks = rank_queries(funcs, emb, ec["axes"], ec["pool_sizes"], ec["max_queries"])
    res = {}
    for P, d in ranks.items():
        for setting in ("cross_opt", "cross_comp", "cross_arch"):
            r = [v for k, v in d.items() if k[0] == setting]
            if r: res[f"{setting}@{P}"] = metrics(r)
    ser = {str(P): [[list(k), v] for k, v in d.items()] for P, d in ranks.items()}
    json.dump(dict(metrics=res, ranks=ser), open(run / f"eval{a.tag}.json", "w"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

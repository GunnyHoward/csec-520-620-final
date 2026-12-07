"""Train one (representation, seed) condition. Ablations: --rep_key r3_addr, or --max_len N --tag _lm. Everything except `--repr` and `--seed` is identical across conditions.
Usage: python scripts/train.py configs/default.yaml --repr r2 --seed 0 [--steps N]
"""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np, torch, yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcsd import data as D
from bcsd.model import Encoder, grad_cache_step
from bcsd.device import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--repr", required=True, choices=D.REPRS)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int)
    ap.add_argument("--rep_key", default=None, help="token field, e.g. r3_addr (address-order ablation)")
    ap.add_argument("--max_len", type=int, default=None, help="length-matched ablation")
    ap.add_argument("--tag", default="")
    ap.add_argument("--micro_batch", type=int, help="override train.micro_batch (reduce if CUDA out of memory)")
    ap.add_argument("--grad_checkpoint", action="store_true", help="lower memory at ~30%% more compute")
    ap.add_argument("--allow_cpu", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); t, m, tc = cfg["train"], cfg["model"], cfg["tokens"]
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = get_device(a.allow_cpu)
    if dev == "cuda":
        torch.cuda.manual_seed_all(a.seed)
    prep = Path("data/prepared")
    key = a.rep_key or a.repr; L = a.max_len or tc["max_len"]
    funcs, seqs = D.load_split("train", key, prep)          # memory-mapped: tokens stay on disk, pages load on demand
    vocab = D.load_vocab(a.repr, prep)
    groups = {}
    for f in funcs:
        groups.setdefault(f["gid"], []).append(f["fid"])
    gids = [g for g, v in groups.items() if len(v) >= 2]
    model = Encoder(len(vocab), m["d_model"], m["heads"], m["ffn"], m["layers"], tc["max_len"],
                    grad_checkpoint=a.grad_checkpoint or t.get("grad_checkpoint", False)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    steps = a.steps or t["steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / t["warmup"]) *
                                              0.5 * (1 + np.cos(np.pi * min(1.0, s / steps))))
    out = Path("runs") / f"{key}{a.tag}_seed{a.seed}"; out.mkdir(parents=True, exist_ok=True)
    log, t0 = [], time.time()
    for step in range(steps):
        batch = random.sample(gids, min(t["batch"], len(gids)))       # distinct groups => no in-batch false negatives
        pairs = [random.sample(groups[g], 2) for g in batch]          # two different builds of the same function
        get = lambda i: seqs.get(i, L, tc["truncation"])
        A = torch.from_numpy(D.pad_batch([get(i) for i, _ in pairs])).to(dev, non_blocking=True)
        P = torch.from_numpy(D.pad_batch([get(j) for _, j in pairs])).to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        loss = grad_cache_step(model, A, P, t["temperature"], a.micro_batch or t["micro_batch"])
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 50 == 0:
            log.append(dict(step=step, loss=float(loss), sec=time.time() - t0,
                            gpu_gb=(torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else 0))); print(log[-1], flush=True)
    torch.save(model.state_dict(), out / "model.pt")
    json.dump(dict(log=log, vocab_size=len(vocab), steps=steps), open(out / "train_log.json", "w"))


if __name__ == "__main__":
    main()

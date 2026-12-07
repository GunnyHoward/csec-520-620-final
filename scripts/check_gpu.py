"""Check that PyTorch sees your GPU, then measure real training speed and memory for THIS model on THIS card.
For each micro-batch size it runs a few GradCache steps at the worst-case length (512 tokens) and reports step time
and peak VRAM, so you can pick the largest micro-batch that fits (8 GB card) and get a measured time estimate.
Usage: python scripts/check_gpu.py configs/default.yaml [--sizes 16 32 64] [--checkpoint]
"""
import argparse, sys, time
from pathlib import Path
import torch, yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcsd.device import get_device
from bcsd.model import Encoder, grad_cache_step

ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--sizes", type=int, nargs="+", default=[16, 32, 64])
ap.add_argument("--checkpoint", action="store_true"); ap.add_argument("--steps", type=int, default=3)
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config)); m, t, tc = cfg["model"], cfg["train"], cfg["tokens"]
dev = get_device()
print(f"settings: batch={t['batch']} steps={t['steps']} len={tc['max_len']} grad_checkpoint={a.checkpoint or t.get('grad_checkpoint', False)}")
best = None
for mb in a.sizes:
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        model = Encoder(tc["vocab_cap"], m["d_model"], m["heads"], m["ffn"], m["layers"], tc["max_len"],
                        grad_checkpoint=a.checkpoint or t.get("grad_checkpoint", False)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        A = torch.randint(2, tc["vocab_cap"], (t["batch"], tc["max_len"]), device=dev); P = A.clone()   # worst case: full-length
        times = []
        for i in range(a.steps + 1):
            torch.cuda.synchronize(); t0 = time.time()
            opt.zero_grad(set_to_none=True); grad_cache_step(model, A, P, t["temperature"], mb); opt.step()
            torch.cuda.synchronize(); times.append(time.time() - t0)
        st = sum(times[1:]) / a.steps                       # skip the warm-up step
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"micro_batch={mb:3d}: {st:6.2f} s/step (worst case, full-length)  peak {peak:5.2f} GiB  "
              f"-> {st * t['steps'] / 3600:5.2f} h per {t['steps']}-step run, x{len(t['seeds']) * 4} runs = {st * t['steps'] * len(t['seeds']) * 4 / 3600:5.1f} h")
        best = (mb, st) if best is None or st < best[1] else best
    except torch.cuda.OutOfMemoryError:
        print(f"micro_batch={mb:3d}: CUDA out of memory (try a smaller size or --checkpoint)")
    finally:
        for v in ("model", "opt", "A", "P"):
            globals().pop(v, None)
if best:
    print(f"\nFastest working micro_batch: {best[0]}. Set train.micro_batch in the config (or pass --micro_batch).")
    print("Real runs are usually faster than this worst case because many functions are shorter than the length cap.")

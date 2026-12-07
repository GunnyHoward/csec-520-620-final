import torch


def get_device(allow_cpu=False, verbose=True):
    """Return 'cuda' or fail loudly. A CPU-only torch install is the most common reason a 'GPU run' is slow,
    so we refuse to silently fall back to CPU unless --allow_cpu is passed."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True      # harmless on Ampere (RTX 30xx); bf16 autocast is used anyway
        torch.backends.cudnn.allow_tf32 = True
        if verbose:
            p = torch.cuda.get_device_properties(0)
            print(f"[device] {p.name}  {p.total_memory / 2**30:.1f} GiB  compute {p.major}.{p.minor}  "
                  f"bf16={torch.cuda.is_bf16_supported()}  torch {torch.__version__}  cuda {torch.version.cuda}", flush=True)
        return "cuda"
    if allow_cpu:
        print("[device] WARNING: running on CPU (very slow)", flush=True)
        return "cpu"
    raise RuntimeError(
        "CUDA is not available to PyTorch.\n"
        f"  torch {torch.__version__}, built with CUDA: {torch.version.cuda}\n"
        "  If 'built with CUDA' is None you installed a CPU-only build: reinstall using the command from "
        "https://pytorch.org/get-started/locally/ (choose Pip + a CUDA build).\n"
        "  If it says a CUDA version, update the NVIDIA driver and check `nvidia-smi` works.\n"
        "  Pass --allow_cpu to run anyway.")

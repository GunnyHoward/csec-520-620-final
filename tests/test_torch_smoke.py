"""Run this FIRST on your machine (needs torch): pytest tests/test_torch_smoke.py
Checks that GradCache gives the same gradients as an ordinary full-batch step, and that the loss can fall."""
import sys; sys.path.insert(0, ".")
import torch
from bcsd.model import Encoder, info_nce, grad_cache_step


def _model():
    torch.manual_seed(0)
    return Encoder(vocab_size=50, d_model=32, heads=4, ffn=64, layers=2, max_len=24)


def test_gradcache_matches_full_batch():
    a = torch.randint(2, 50, (16, 20)); p = torch.randint(2, 50, (16, 20))
    m1, m2 = _model(), _model()
    info_nce(m1(a), m1(p), 0.1).backward()
    grad_cache_step(m2, a, p, 0.1, micro=4, amp=False)
    for (n, x), (_, y) in zip(m1.named_parameters(), m2.named_parameters()):
        assert torch.allclose(x.grad, y.grad, atol=1e-4, rtol=1e-3), n


def test_loss_decreases_on_toy_pairs():
    m = _model(); opt = torch.optim.AdamW(m.parameters(), 1e-3)
    base = torch.randint(2, 50, (32, 20)); noisy = base.clone(); noisy[:, ::7] = 3
    first = last = None
    for i in range(60):
        opt.zero_grad(); l = grad_cache_step(m, base, noisy, 0.1, micro=8, amp=False); opt.step()
        first = first if first is not None else float(l); last = float(l)
    assert last < first


def test_grad_checkpoint_matches():
    torch.manual_seed(0); a = torch.randint(2, 50, (8, 20))
    m1 = Encoder(50, 32, 4, 64, 2, 24, grad_checkpoint=False); m2 = Encoder(50, 32, 4, 64, 2, 24, grad_checkpoint=True)
    m2.load_state_dict(m1.state_dict())
    m1(a).sum().backward(); m2(a).sum().backward()
    for (n, x), (_, y) in zip(m1.named_parameters(), m2.named_parameters()):
        assert torch.allclose(x.grad, y.grad, atol=1e-5, rtol=1e-4), n


import pytest
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_runs_on_gpu_with_bf16():
    m = Encoder(50, 64, 4, 128, 2, 32).cuda(); a = torch.randint(2, 50, (16, 32)).cuda(); p = a.clone()
    loss = grad_cache_step(m, a, p, 0.1, micro=4)
    assert loss.is_cuda and torch.isfinite(loss)

import math
import torch
import torch.utils.checkpoint as ckpt
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """Same architecture for every representation. Dropout is 0 so GradCache's two forward passes agree."""
    def __init__(self, vocab_size, d_model=512, heads=8, ffn=2048, layers=6, max_len=512, grad_checkpoint=False):
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, ffn, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, ids):                       # ids: (B, L) with 0 = pad
        mask = ids.ne(0)
        x = self.tok(ids) + self.pos(torch.arange(ids.size(1), device=ids.device))[None]
        if self.grad_checkpoint and torch.is_grad_enabled():      # trade ~30% extra compute for much less activation memory
            for layer in self.enc.layers:
                x = ckpt.checkpoint(layer, x, src_key_padding_mask=~mask, use_reentrant=False)
        else:
            x = self.enc(x, src_key_padding_mask=~mask)
        x = self.norm(x)
        m = mask.unsqueeze(-1).to(x.dtype)
        return F.normalize((x * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)   # mean pooling


def info_nce(a, p, tau):
    """Symmetric InfoNCE. Row i of `a` and `p` are two builds of the same function; every other row is a
    different function (groups are distinct within a batch), so there are no in-batch false negatives."""
    logits = a.float() @ p.float().T / tau
    y = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


def grad_cache_step(model, a_ids, p_ids, tau, micro, amp=True):
    """GradCache (Gao et al., 2021): (1) embed everything without grad, (2) compute loss and d loss/d embedding,
    (3) re-run micro-batches with grad and backprop the cached embedding gradients."""
    chunks = lambda x: list(torch.split(x, micro))
    ac, pc = chunks(a_ids), chunks(p_ids)
    ctx = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and a_ids.is_cuda)
    with torch.no_grad(), ctx():
        ea = torch.cat([model(c) for c in ac]); ep = torch.cat([model(c) for c in pc])
    ea, ep = ea.float().detach().requires_grad_(), ep.float().detach().requires_grad_()
    loss = info_nce(ea, ep, tau)
    loss.backward()
    for cs_, g in ((ac, ea.grad), (pc, ep.grad)):
        for c, gc in zip(cs_, torch.split(g, micro)):
            with ctx():
                e = model(c)
            (e.float() * gc).sum().backward()
    return loss.detach()

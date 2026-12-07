"""R2/R3 token generation from pyvex IRSBs, following Table II (VEX normalization)."""
import re
from dataclasses import dataclass

import pyvex

SP_NAMES = {"rsp", "esp", "sp"}
FP_NAMES = {"rbp", "ebp", "bp", "x29", "fp"}
IP_NAMES = {"rip", "eip", "ip", "pc"}
FLAG_NAMES = {"eflags", "rflags", "flags", "nzcv"}


@dataclass
class NormCfg:
    const_max: int = 255
    thunks: str = "collapse"   # collapse | drop
    imark: str = "drop"        # drop | boundary
    widths: str = "preserve"   # preserve | merge


def reg_class(arch, offset, size=8):
    """Abstract class for a register offset: SP, FP, IP, FLAGS, VEC or GEN (never raw names)."""
    try:
        name = arch.translate_register_name(offset, size)
    except Exception:
        name = None
    if not name:
        return "REG_GEN"
    n = name.lower()
    if n in SP_NAMES: return "REG_SP"
    if n in FP_NAMES: return "REG_FP"
    if n in IP_NAMES: return "REG_IP"
    if n in FLAG_NAMES or n.startswith("cc_"): return "REG_FLAGS"
    if n.startswith(("xmm", "ymm", "zmm", "st", "mm")): return "REG_VEC"
    return "REG_GEN"


def op_token(op, cfg):
    name = op.replace("Iop_", "").replace("Ity_", "")
    return re.sub(r"\d+", "", name) if cfg.widths == "merge" else name


def const_token(con, cfg, as_addr=False):
    if as_addr:
        return "ADDR"
    bits = getattr(con, "size", 64)
    v = int(con.value)
    if v >= 1 << (bits - 1):          # interpret as signed
        v -= 1 << bits
    return f"C:{v}" if abs(v) <= cfg.const_max else "CONST"


class BlockTokenizer:
    """Tokenizes one IRSB. Temporaries are renumbered by first appearance within the block."""

    def __init__(self, arch, cfg):
        self.arch, self.cfg = arch, cfg
        self.tmps = {}

    def tmp(self, t):
        if t not in self.tmps:
            self.tmps[t] = len(self.tmps)
        return f"T{self.tmps[t]}"

    def expr(self, e):
        tag = e.tag
        c = self.cfg
        if tag == "Iex_RdTmp":
            return [self.tmp(e.tmp)]
        if tag == "Iex_Const":
            return [const_token(e.con, c)]
        if tag == "Iex_Get":
            try:
                size = pyvex.const.get_type_size(e.ty) // 8
            except Exception:
                size = 8
            t = ["GET", reg_class(self.arch, e.offset, size)]
            return t + ([op_token(e.ty, c)] if c.widths == "preserve" else [])
        if tag == "Iex_Load":
            t = ["LOAD"] + ([op_token(e.ty, c)] if c.widths == "preserve" else [])
            return t + self.expr(e.addr)
        if tag in ("Iex_Unop", "Iex_Binop", "Iex_Triop", "Iex_Qop"):
            out = [op_token(e.op, c)]
            for a in e.args:
                out += self.expr(a)
            return out
        if tag == "Iex_ITE":
            return ["ITE"] + self.expr(e.cond) + self.expr(e.iftrue) + self.expr(e.iffalse)
        if tag == "Iex_CCall":
            # condition-code thunk computation; args are flag-state temporaries/constants
            return ["FLAGS_CALC"]
        if tag in ("Iex_GetI", "Iex_Binder", "Iex_VECRET", "Iex_GSPTR"):
            return [tag.replace("Iex_", "").upper()]
        return [tag.replace("Iex_", "").upper()]

    def stmt(self, s):
        tag, c = s.tag, self.cfg
        if tag == "Ist_IMark":
            return ["<I>"] if c.imark == "boundary" else []
        if tag == "Ist_NoOp" or tag == "Ist_AbiHint":
            return []
        if tag == "Ist_Put":
            rc = reg_class(self.arch, s.offset)
            if rc == "REG_FLAGS" and c.thunks == "drop":
                return []
            if rc == "REG_IP":          # instruction-pointer updates are build-specific noise
                return []
            return ["PUT", rc] + self.expr(s.data)
        if tag == "Ist_WrTmp":
            if s.data.tag == "Iex_CCall" and c.thunks == "drop":
                return []
            return ["WRTMP", self.tmp(s.tmp)] + self.expr(s.data)
        if tag == "Ist_Store":
            return ["STORE"] + self.expr(s.addr) + self.expr(s.data)
        if tag == "Ist_Exit":
            return ["EXIT"] + self.expr(s.guard) + ["ADDR"] + [s.jk.replace("Ijk_", "").upper()]
        # StoreG, LoadG, CAS, LLSC, Dirty, MBE ...: keep the statement family only
        return [tag.replace("Ist_", "").upper()]

    def block(self, irsb):
        toks = []
        for s in irsb.statements:
            toks += self.stmt(s)
        jk = irsb.jumpkind.replace("Ijk_", "")
        if jk == "Call":
            toks += ["CALL"]                       # callee identity masked
        elif jk == "Ret":
            toks += ["RET"]
        else:
            nxt = irsb.next
            toks += ["NEXT"] + (["ADDR"] if nxt.tag == "Iex_Const" else self.expr(nxt)) + [jk.upper()]
        return toks

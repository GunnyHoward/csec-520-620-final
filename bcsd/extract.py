"""Function extraction and R0-R3 construction from an (unstripped) ELF.

Symbols are used ONLY for function boundaries and the (project, name) label; they never enter a token sequence.
"""
import hashlib
from dataclasses import dataclass, field

import archinfo
import capstone as cs
import pyvex
from elftools.elf.elffile import ELFFile
from elftools.elf.sections import SymbolTableSection

from .vexnorm import BlockTokenizer, NormCfg, reg_class, SP_NAMES, FP_NAMES

ARCHS = {
    "EM_X86_64": (archinfo.ArchAMD64, cs.CS_ARCH_X86, cs.CS_MODE_64),
    "EM_AARCH64": (archinfo.ArchAArch64, cs.CS_ARCH_ARM64, cs.CS_MODE_ARM),
}


@dataclass
class LiftCfg:
    opt_level: int = 0
    max_inst: int = 99
    max_blocks: int = 2000


def list_functions(elf):
    """(name, addr, size, shndx) for sized FUNC symbols in .symtab. Addresses with several distinct names
    (aliases) are skipped: alias sets differ between builds, so their label would be unreliable."""
    by_addr = {}
    for sec in elf.iter_sections():
        if isinstance(sec, SymbolTableSection):
            for sym in sec.iter_symbols():
                if sym["st_info"]["type"] == "STT_FUNC" and sym["st_size"] > 0 and sym["st_shndx"] != "SHN_UNDEF":
                    by_addr.setdefault((sym["st_value"], sym["st_size"], sym["st_shndx"]), set()).add(sym.name)
    return [(next(iter(names)), a, sz, sh) for (a, sz, sh), names in sorted(by_addr.items(), key=lambda kv: kv[0][0])
            if len(names) == 1]


def func_bytes(elf, addr, size, shndx):
    sec = elf.get_section(shndx)
    off = addr - sec["sh_addr"]
    return sec.data()[off:off + size]


# ---------------- R0 / R1 ----------------
def r0_tokens(code):
    return code.hex()          # one hex string; bcsd.data decodes it to byte ids (old list-of-tokens files still load)


def _regcls(name):
    n = name.lower()
    if n in SP_NAMES: return "REG_SP"
    if n in FP_NAMES: return "REG_FP"
    return "REG_GEN"


def r1_tokens(md, code, addr, cfg: NormCfg):
    """Normalized disassembly: mnemonic + operand-class tokens. Same small-constant rule as R2."""
    toks, n = [], 0
    lo, hi = addr, addr + len(code)
    for ins in md.disasm(code, addr):
        n += 1
        mn = ins.mnemonic
        is_ctl = ins.group(cs.CS_GRP_JUMP) or ins.group(cs.CS_GRP_CALL) or ins.group(cs.CS_GRP_RET)
        toks.append(mn)
        for op in ins.operands:
            if op.type == cs.CS_OP_REG:
                toks.append(_regcls(ins.reg_name(op.reg)))
            elif op.type == cs.CS_OP_IMM:
                toks.append("ADDR" if is_ctl else (f"C:{op.imm}" if abs(op.imm) <= cfg.const_max else "CONST"))
            elif op.type == cs.CS_OP_MEM:
                toks.append("MEM")
            else:
                toks.append("OPND")
    return toks, n


# ---------------- R2 / R3 ----------------
def lift_function(code, addr, arch, lcfg: LiftCfg):
    """Recursive-descent lift from the entry. Returns ({block_addr: irsb}, n_indirect)."""
    lo, hi = addr, addr + len(code)
    blocks, work, n_indirect = {}, [addr], 0
    while work and len(blocks) < lcfg.max_blocks:
        a = work.pop()
        if a in blocks or not (lo <= a < hi):
            continue
        off = a - lo
        irsb = pyvex.lift(code[off:], a, arch, max_inst=lcfg.max_inst, opt_level=lcfg.opt_level)
        blocks[a] = irsb
        for t, _ in successors(irsb, a, lo, hi):
            work.append(t)
        if irsb.next.tag != "Iex_Const" and irsb.jumpkind in ("Ijk_Boring",):
            n_indirect += 1
    return blocks, n_indirect


def successors(irsb, start, lo, hi):
    """Direct successors inside the function, in deterministic order (conditional targets first, then next)."""
    out = []
    for s in irsb.statements:
        if s.tag == "Ist_Exit":
            out.append((int(s.dst.value), "cond"))
    jk = irsb.jumpkind
    end = start + irsb.size
    if irsb.next.tag == "Iex_Const" and jk == "Ijk_Boring":
        out.append((int(irsb.next.con.value), "next"))
    elif jk == "Ijk_Call":
        out.append((end, "fall"))             # return site
    elif jk not in ("Ijk_Ret",) and irsb.next.tag == "Iex_Const":
        out.append((int(irsb.next.con.value), "next"))
    seen, res = set(), []
    for t, k in out:
        if lo <= t < hi and t not in seen:
            seen.add(t)
            res.append((t, k))
    return res


def serialize_order(blocks, entry, lo, hi, order="dfs"):
    if order == "address":
        return sorted(blocks)
    seen, out, stack = set(), [], [entry]
    while stack:
        a = stack.pop()
        if a in seen or a not in blocks:
            continue
        seen.add(a); out.append(a)
        succ = [t for t, _ in successors(blocks[a], a, lo, hi)]
        stack.extend(reversed(succ))          # visit first successor first
    out += [a for a in sorted(blocks) if a not in seen]   # unreachable-from-entry blocks, if any
    return out


def r2_r3_tokens(blocks, arch, entry, lo, hi, ncfg: NormCfg, order="dfs"):
    r2 = []
    for a in sorted(blocks):                         # R2: linear, address order
        r2 += BlockTokenizer(arch, ncfg).block(blocks[a])
    ordr = serialize_order(blocks, entry, lo, hi, order)
    idx = {a: i for i, a in enumerate(ordr)}
    r3 = []
    for a in ordr:                                   # R3: same block tokens + boundary and successor tokens
        r3 += ["<BB>"] + BlockTokenizer(arch, ncfg).block(blocks[a])
        for t, _ in successors(blocks[a], a, lo, hi):
            r3 += ["<SUCC>", f"B{min(idx[t], 255)}"] if t in idx else []
        r3 += ["</BB>"]
    return r2, r3


def extract_binary(path, ncfg: NormCfg, lcfg: LiftCfg, r3_order="dfs"):
    """Yield one record per function. Failures are recorded (ok=False), never silently dropped."""
    with open(path, "rb") as f:
        elf = ELFFile(f)
        arch_cls, cs_arch, cs_mode = ARCHS[elf["e_machine"]]
        arch = arch_cls()
        md = cs.Cs(cs_arch, cs_mode)
        md.detail = True
        for name, addr, size, shndx in list_functions(elf):
            rec = {"name": name, "addr": addr, "size": size, "ok": False, "err": None}
            try:
                code = func_bytes(elf, addr, size, shndx)
                r1, n_ins = r1_tokens(md, code, addr, ncfg)
                blocks, n_ind = lift_function(code, addr, arch, lcfg)
                r2, r3 = r2_r3_tokens(blocks, arch, addr, addr, addr + size, ncfg, r3_order)
                r3_addr = r2_r3_tokens(blocks, arch, addr, addr, addr + size, ncfg, "address")[1] if r3_order == "dfs" else None
                rec.update(ok=bool(r1 and r2), n_instr=n_ins, n_indirect=n_ind, n_blocks=len(blocks),
                           r0=r0_tokens(code), r1=r1, r2=r2, r3=r3, r3_addr=r3_addr)
            except Exception as e:                    # lift/disasm failure: counted in coverage stats
                rec["err"] = f"{type(e).__name__}: {e}"[:200]
            yield rec

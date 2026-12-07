"""BinKit filename parsing. The BinKit README lists the exact vocabularies (architectures, optimization levels,
compiler names) but does not document the filename layout, so we locate those tokens instead of assuming positions.
Expected shape (verify on your copy with scripts/inspect_dataset.py):
    <package>-<version>_<compiler>_<arch>_<opt>_<program>          e.g. coreutils-8.32_gcc-8.2.0_x86_64_O3_ls
Override with --regex (named groups: pkg, compiler, arch, opt, program) if your copy differs."""
import re
from pathlib import Path

ARCHS = ["x86_32", "x86_64", "arm_32", "arm_64", "mips_32", "mips_64", "mipseb_32", "mipseb_64"]
OPTS = ["O0", "O1", "O2", "O3", "Os", "Ofast"]
ELF_MACHINE = {"x86_64": "EM_X86_64", "arm_64": "EM_AARCH64", "x86_32": "EM_386", "arm_32": "EM_ARM"}

DEFAULT_REGEX = (r"^(?P<pkg>.+?)[-_](?P<compiler>clang-obfus-[a-z]+(?:-[\d.]+)?|gcc-[\d.]+|clang-[\d.]+)"
                 r"_(?P<arch>" + "|".join(ARCHS) + r")_(?P<opt>" + "|".join(OPTS) + r")_(?P<program>.+)$")


def project_of(pkg):
    """Strip the version so all versions of a package land in the SAME split (versions are near-duplicates)."""
    return re.sub(r"[-_]v?\d[\w.+~]*$", "", pkg)


def parse(path, regex=DEFAULT_REGEX):
    m = re.match(regex, Path(path).name)
    if not m:
        return None
    d = m.groupdict()
    return dict(path=str(path), package=d["pkg"], project=project_of(d["pkg"]), compiler=d["compiler"],
                arch=d["arch"], opt=d["opt"], program=d["program"])

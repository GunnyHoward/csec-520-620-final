# BCSD input-representation experiments

One encoder, one training recipe; only the input (R0 bytes, R1 normalized disassembly, R2 linear VEX, R3 VEX+CFG) changes.

## Running on your NVIDIA GPU (RTX 3060 Ti, 8 GB)
```
nvidia-smi                                   # driver must work
# Install a CUDA build of PyTorch with the command from https://pytorch.org/get-started/locally/ (Pip + CUDA).
# `pip install torch` alone can give a CPU-only build on some systems. Do this BEFORE pip install -r requirements.txt, or remove torch from it.
python scripts/check_gpu.py configs/default.yaml --sizes 16 32 64      # prints GPU name, step time and peak VRAM per micro-batch size
python scripts/check_gpu.py configs/default.yaml --sizes 32 64 --checkpoint   # if sizes OOM: lower memory, ~30% slower
pytest tests/test_torch_smoke.py             # includes a test that runs on the GPU in bf16
```
- `train.py` and `evaluate.py` now **stop with an explanation if CUDA is not available** instead of silently using the CPU (`--allow_cpu` overrides).
  Training prints the peak GPU memory in its log, so you can confirm the GPU is being used (also watch `nvidia-smi` while it runs).
- The 3060 Ti is an Ampere card (compute capability 8.6), which supports bf16, so the bf16 autocast in the code applies.
- Pick `train.micro_batch` from `check_gpu.py`; the effective batch (128) is unchanged because GradCache accumulates it. If the largest size OOMs, use `--micro_batch N` or `--grad_checkpoint`.
- `check_gpu.py` times full-length (512-token) inputs, the worst case, and multiplies out to all 12 main runs, so you get a measured time estimate before committing.
- Long jobs: ~12 runs. Run them sequentially on the one GPU (not in parallel: they would compete for the 8 GB). Use `tmux` or `nohup` so a closed terminal doesn't kill them.
- For bulk lifting (CPU-bound, not GPU), use the cluster as in the original plan.

## Running the main runs: `scripts/run_all.sh`
```
bash scripts/run_all.sh                                    # r0..r3, seed 0, train.steps from the config (3000); sequential, resumable
bash scripts/run_all.sh --seeds "0 1 2"                    # add seeds later if time allows (set train.seeds in the config to match, for analyze.py)
bash scripts/run_all.sh --reprs "r2 r3"                    # a slice (e.g. one per GPU host)
bash scripts/run_all.sh --seeds 0 -- --micro_batch 64      # args after -- go to train.py only
```
Skips runs that already have `runs/<name>/eval.json`; evaluates only if `model.pt` exists; logs to `logs/<name>.log`; writes GPU/host/versions to
`runs/<name>/host.txt`; a failed run does not stop the others (non-zero exit at the end). A run killed mid-training restarts from scratch (no mid-run
checkpoints). Run it inside `tmux`/`nohup`. Ablations are separate commands (see "Run order"). Control flow tested with stub scripts only; it has not driven real training.

## Memory and speed of `prepare.py` (streaming rewrite)
The first version loaded every lifted record (five Python string-token lists per function build) into RAM at once, which runs out of memory
on a few hundred thousand functions. It now streams in three parallel passes and keeps only compact data:
- **Pass A (scan):** per record, keep small metadata and a MinHash of R1; discard tokens immediately. Cached in `data/prepared/_scan_cache.pkl`,
  so changing the split or dedup threshold re-runs in seconds (the cache key covers the files, `min_instructions`, `dedup_perms` and the datasketch version).
- Grouping, coverage rule, size filter, project split and near-duplicate removal run on that metadata only.
- **Pass B/C:** re-read only the kept records, count vocabularies from kept train functions, and write `uint16` id arrays as memory-mapped `.npy` files
  (`data/prepared/{split}_{rep}_data.npy` + `_off.npy`, ~2 bytes/token). `train.py`, `evaluate.py` and `leakage.py` read these directly, so training
  also never holds token strings in RAM.
```
pip install orjson            # optional, ~3x faster JSON parsing
python scripts/prepare.py configs/default.yaml --workers 8     # default: min(8, cores-1); lower it if RAM is tight
```
Measured here (synthetic data, 19,200 records, 37 MB gzipped): peak memory of the largest process 448 MB, 26 s with 2 workers; the old
load-everything approach was killed by this sandbox's 8 GB limit on the same data. For your real data I expect a few GB in the main process (metadata, hashes and
the encoded arrays), well inside 32 GB, but I have not measured it on BinKit. Lifted files from the old `lift_all.py` still load (R0 as a token list is
handled); new lifts store R0 as one hex string, which is smaller. Delete any old `data/prepared/*.pkl` from the earlier version; they are unused.
Fixed along the way: datasketch >= 2.0 raised an error when rebuilding stored MinHashes (needs an explicit scheme); `tests/test_prepare.py` covers it.

## Getting the dataset (BinKit 2.0)
BinKit hosts its compiled dataset on Google Drive (link in the BinKit README, which says the link may change). Per that README,
the dataset has 8 architectures (`x86_32, x86_64, arm_32, arm_64, mips_32, mips_64, mipseb_32, mipseb_64`), 6 optimization levels
(`O0 O1 O2 O3 Os Ofast`), and many compiler versions (gcc 4.9.4 ... 11.2.0, clang 4.0.0 ... 13.0.0, plus obfuscating clang variants).
```
bash scripts/fetch_binkit.sh data/binkit_raw    # saves data/binkit_raw/binkit_dataset.7z, extracts beside it (untested: no Drive access); check free disk first
python scripts/inspect_dataset.py data/binkit_raw             # WEEK 1: confirm the filename pattern parses; see projects/arch/compiler/opt counts
#   -> if files are listed as UNPARSED, set data.select.regex in the config (named groups: pkg, compiler, arch, opt, program)
# edit configs/default.yaml: eval.axes (pin ONE gcc and ONE clang version that exist in your copy), data.select (projects, programs_per_project)
python scripts/make_manifest.py configs/default.yaml          # keeps only (project, program) with ALL selected builds; writes data/manifest.csv
python scripts/check_dataset.py configs/default.yaml --sample 300   # ELF arch matches filename? .symtab present? labelled functions per binary
```
Choosing the split (do this BEFORE training, from structure only, never from results):
```
python scripts/propose_split.py configs/default.yaml --pin coreutils=train   # prints a train/val/test YAML snippet; paste under `data:`
```
It weights projects by distinct function names, orders them by a seeded hash, and fills test then val then train. Record the seed and pins in the paper.
After `prepare.py`, look at `report.json`: if the test set has fewer functions than a pool size in `eval.pool_sizes`, lower that pool size
(e.g. to 1000) and say so in the paper; the pool then holds all available functions and the label would otherwise be misleading.

Things to decide/verify (I could not check them against the real archive):
- **Filename pattern.** The default regex assumes `<package>-<version>_<compiler>_<arch>_<opt>_<program>`. It is a best guess from BinKit's
  documented vocabulary; `inspect_dataset.py` tells you immediately if it is wrong.
- **Symbols.** Labels and function boundaries come from `.symtab`. `check_dataset.py` fails if binaries are stripped.
  Binaries with symbol aliases (one address, several names) are skipped by `extract.py` because alias sets differ between builds.
- **Project = package without version** (`foo-1.0` and `foo-1.1` -> `foo`), so all versions fall in the same split. GNU packages also share
  gnulib code across projects; `prepare.py` removes val/test functions that near-duplicate train functions, but report how many (`dedup_vs_train`).
- **Pin compiler versions.** Cross-compiler compares `gcc-X` vs `clang-Y`; leaving versions unpinned would mix in version differences. The defaults
  (`gcc-8.2.0`, `clang-8.0.0`) are examples taken from BinKit's list; confirm they exist for every project/arch you pick.
- **Subset size.** The full dataset has ~372k binaries; `programs_per_project` takes a deterministic (hash-based) subsample of programs, keeping all
  builds of each chosen program. Use your Week-1 seconds/binary to size it. Project count: see the earlier discussion (8 to 12, driven by post-filter test-set size).
- **Missing builds.** `make_manifest.py` drops any (project, program) lacking one of the selected builds (BinKit notes some missing binaries, e.g. gsl with Ofast).

## Status: what was tested
| Part | Tested? |
|---|---|
| `extract.py`, `vexnorm.py` (R0-R3 on real gcc x86-64 binaries), `lift_all.py` (toy projects, earlier version) | Yes |
| `data.py` / `prepare.py` streaming rewrite and `leakage.py` (`tests/test_prepare.py`, synthetic lifted files) | Yes |
| `train.py` / `evaluate.py` changes for memory-mapped data | **No** (need torch; only compiled) |
| `evalcore.py`, `stats.py` (`tests/test_numpy.py`, 5 passing) | Yes |
| **AArch64 lifting/disassembly** | **No** (no cross-compiler or ARM binaries available when written). Run the Week-1 pilot on real BinKit ARM binaries first. |
| `model.py`, `train.py`, `evaluate.py`, `device.py`, `check_gpu.py` (need torch + CUDA) | **No** (sandbox had no GPU or torch; files compile). Run `pytest tests/test_torch_smoke.py` first; it checks GradCache gradients equal a full-batch step. |
| `binkit.py`, `inspect_dataset.py`, `make_manifest.py`, `check_dataset.py` (on a fake BinKit-style tree: version merging, unparsed file, stripped binary all detected) | Yes, on synthetic names only |
| `fetch_binkit.sh` (Google Drive download) | **No.** Needs network access to Drive |
| `analyze.py`, `leakage.py` | Not run on real data (leakage needs >=2 architectures) |

## Run order
```
pip install -r requirements.txt            # then `pip freeze | grep -Ei "angr|pyvex|archinfo|capstone|pyelftools|torch"` and record it
pytest tests/                               # numpy tests + torch smoke test
# 0. DATA (see "Getting the dataset" below): fetch_binkit.sh -> inspect_dataset.py -> edit config -> make_manifest.py -> check_dataset.py
python scripts/lift_all.py configs/default.yaml --workers 8      # cluster; prints seconds/binary for the Week-1 pilot
# 2. fill data.{train,val,test}_projects in the config (choose test projects BEFORE seeing results), then
python scripts/prepare.py configs/default.yaml                   # data/prepared/report.json feeds the coverage/dataset tables
python scripts/leakage.py                                        # architecture-leakage check
# 3. main runs: 4 conditions x 3 seeds
for r in r0 r1 r2 r3; do for s in 0; do   # one seed, 3000 steps (train.steps)
  python scripts/train.py configs/default.yaml --repr $r --seed $s && python scripts/evaluate.py configs/default.yaml --repr $r --seed $s
done; done
python scripts/analyze.py configs/default.yaml --pool 10000      # main table + paired H1 differences
# 4. ablations (train AND evaluate with matching flags)
python scripts/train.py    configs/default.yaml --repr r3 --rep_key r3_addr --seed 0
python scripts/evaluate.py configs/default.yaml --repr r3 --rep_key r3_addr --seed 0
python scripts/train.py    configs/default.yaml --repr r2 --max_len <avg R1 length> --tag _lm --seed 0
python scripts/evaluate.py configs/default.yaml --repr r2 --max_len <avg R1 length> --tag _lm --seed 0
```

## Design decisions the code makes (check each against your paper text)
- **Groups** are keyed `(project, program, function name)`, not `(project, name)`: names like `main` repeat across programs. Groups with the same name twice in one build configuration are dropped as ambiguous.
- **Coverage + size filters are group-level:** a group survives only if *every* build lifted, passed `min_instructions`, and (if `exclude_indirect`) has no unresolved indirect jumps. This keeps all four representations on the same function set.
- **Temporaries are renumbered per block, not per function** (Table II says per function). Per-function numbering gives unbounded token ids and blows the 16k vocabulary. Update Table II to say "per basic block".
- **Constants:** the same `const_max` rule is applied to R1 immediates and R2/R3 constants, so R1 and R2 see equal constant information.
- **Instruction-pointer Puts are dropped** from R2/R3 (build-specific). Flag Puts are dropped or collapsed per `norm.thunks`; condition-code calls become `FLAGS_CALC`. In `drop` mode the CCall *expression* still emits `FLAGS_CALC` (an expression can't be deleted); only its flag-register Puts and standalone CCall assignments are removed.
- **R2 is address order; R3 is DFS with `<BB>/<SUCC> Bk/</BB>` tokens.** Blocks come from recursive descent from the entry; R2 sorts the discovered blocks by address (unreachable padding is not lifted).
- **Training pairs** are any two builds of a function (mixed across all three axes). Batches contain each group once, so there are no in-batch false negatives. Dropout is 0 (needed for exact GradCache).
- **Pools:** per query, the positive plus the first P-1 items of a fixed permutation of other functions in the target configuration, seeded by (setting, configs, group). Identical across conditions and seeds. If the test set is smaller than P, the pool is smaller; check `n` in the output.
- **Seeds:** bootstrap CIs resample queries after averaging over seeds; seed SD is reported separately.

## Known issues / watch-outs
- **Sequence length.** On toy functions R2/R3 were ~10x longer than R1 and 94% exceeded 512 tokens. On real code expect heavy truncation of R2/R3 and a large confound. Check `truncation_rate` in `report.json` before training; consider a larger `max_len`, or the length-matched ablation as a primary control, and record this decision.
- `head` truncation keeps the function prologue, which is nearly identical across functions; consider whether that is what you want.
- Unlifted regions: R2/R3 cover only reachable code from the entry (plus blocks reached by direct jumps).
- BinKit file naming: write your own `manifest.csv` after inspecting the dataset; no filename parser is included on purpose.

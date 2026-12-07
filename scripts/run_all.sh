#!/usr/bin/env bash
# Run (representation x seed) training + evaluation sequentially, resumably. One GPU = one instance of this script.
#
# Usage:
#   bash scripts/run_all.sh [--reprs "r0 r1 r2 r3"] [--seeds "0"] [--config configs/default.yaml] [--python python] [-- extra train.py args]
# Examples:
#   bash scripts/run_all.sh                                   # 4 main runs: r0..r3, seed 0, steps from the config (train.steps)
#   bash scripts/run_all.sh --seeds "0 1 2"                   # more seeds later, if time allows
#   bash scripts/run_all.sh --reprs "r2 r3"                   # a slice for this host
#   bash scripts/run_all.sh --seeds 0 -- --micro_batch 64     # extra args go to train.py only
#
# Behaviour: skips a run whose runs/<repr>_seed<s>/eval.json exists; if model.pt exists but eval.json does not, only evaluates.
# Logs go to logs/<repr>_seed<s>.log; the GPU/host/package versions are saved to runs/<repr>_seed<s>/host.txt.
# A failed run does not stop the others; the script exits non-zero at the end if any run failed.
# Ablations are not included (they need --rep_key / --max_len / --tag): see the README.
set -uo pipefail

REPRS="r0 r1 r2 r3"; SEEDS="0"; CONFIG="configs/default.yaml"; PY="python"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --reprs) REPRS="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --python) PY="$2"; shift 2 ;;
    --) shift; break ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1 (use -- before extra train.py args)"; exit 2 ;;
  esac
done
EXTRA=("$@")

cd "$(dirname "$0")/.."                       # run from the project root so data/prepared and runs/ resolve
[[ -f "$CONFIG" ]] || { echo "Config not found: $CONFIG"; exit 2; }
[[ -f data/prepared/vocabs.pkl ]] || { echo "data/prepared/ is missing: run scripts/prepare.py (or copy it here) first"; exit 2; }
mkdir -p logs runs
failed=(); done_=(); skipped=()
total=$(( $(wc -w <<<"$REPRS") * $(wc -w <<<"$SEEDS") )); n=0
STEPS=$("$PY" -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['train']['steps'])" 2>/dev/null || echo "?")
echo "[run_all] $(date '+%F %T') host=$(hostname) runs=$total steps=$STEPS reprs='$REPRS' seeds='$SEEDS' extra='${EXTRA[*]:-}'"

for r in $REPRS; do
  for s in $SEEDS; do
    n=$((n + 1)); name="${r}_seed${s}"; dir="runs/$name"; log="logs/$name.log"
    if [[ -f "$dir/eval.json" ]]; then echo "[run_all] ($n/$total) $name: done already, skipping"; skipped+=("$name"); continue; fi
    mkdir -p "$dir"
    { echo "host: $(hostname)"; echo "date: $(date '+%F %T')"
      nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "gpu: nvidia-smi unavailable"
      "$PY" -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda)" 2>/dev/null
      "$PY" -m pip freeze 2>/dev/null | grep -Ei '^(torch|numpy|datasketch|angr|pyvex|archinfo)==' ; } > "$dir/host.txt"
    t0=$SECONDS
    if [[ ! -f "$dir/model.pt" ]]; then
      echo "[run_all] ($n/$total) $name: training"
      "$PY" scripts/train.py "$CONFIG" --repr "$r" --seed "$s" "${EXTRA[@]+"${EXTRA[@]}"}" >"$log" 2>&1 \
        || { echo "[run_all] $name: TRAIN FAILED (see $log)"; tail -n 5 "$log"; failed+=("$name"); continue; }
    else
      echo "[run_all] ($n/$total) $name: model.pt found, skipping training"
    fi
    echo "[run_all] ($n/$total) $name: evaluating"
    "$PY" scripts/evaluate.py "$CONFIG" --repr "$r" --seed "$s" >>"$log" 2>&1 \
      || { echo "[run_all] $name: EVAL FAILED (see $log)"; tail -n 5 "$log"; failed+=("$name"); continue; }
    echo "[run_all] $name finished in $(( (SECONDS - t0) / 60 )) min"; done_+=("$name")
  done
done

echo "[run_all] $(date '+%F %T') finished: ${#done_[@]} run, ${#skipped[@]} skipped, ${#failed[@]} failed"
[[ ${#failed[@]} -eq 0 ]] || { echo "[run_all] failed: ${failed[*]}"; exit 1; }

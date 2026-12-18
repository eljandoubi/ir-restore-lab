#!/usr/bin/env bash
# Run the whole study: prepare, classical, detector, run, report, figures.
#
#   scripts/run_all.sh --source path/to/LLVIP.zip   full run, meant for a GPU machine
#   scripts/run_all.sh --quick                      tiny run on a synthetic archive
#
# Options:
#   --source PATH   zip file or folder with LLVIP, required unless --quick
#   --quick         64 x 64 frames, a tiny U-Net and a few steps: minutes on a CPU
#   --out DIR       results folder (results, or results_quick with --quick)
#   --data DIR      folder of the cache and of the synthetic archive (data)
#   --models DIR    folder of the weights (models, or models_quick with --quick)
#
# The commands are the console scripts of the package, so run pip install -e . first.
# Without a git checkout, set IR_RESTORE_COMMIT to the commit hash so that the result
# files record the code version.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
source_path="" quick=0 out="" data="data" models=""

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --source) source_path="${2:?--source needs a path}"; shift 2 ;;
    --quick) quick=1; shift ;;
    --out) out="${2:?--out needs a folder}"; shift 2 ;;
    --data) data="${2:?--data needs a folder}"; shift 2 ;;
    --models) models="${2:?--models needs a folder}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ "$quick" = 1 ]; then
  out="${out:-results_quick}"
  models="${models:-models_quick}"
  source_path="${source_path:-$data/smoke.zip}"
  cache="$data/smoke64.npz"
  prepare_args=(--size 64 --test-count 12 --clip-count 6)
  classical_args=(--no-lpips)
  detector_args=(--iterations 3 --train-frames 12 --batch-size 2 --min-size 64 --no-pretrained)
  run_args=(--ns 4 --seeds 0 1 --steps 6 --ks 1 2 --detect-n 4 --stability-n 4 --no-lpips --quick)
  report_args=(--detail-n 4)
  figures_args=(--n 4 --ks 1 2 --crop 32)
else
  if [ -z "$source_path" ]; then
    echo "--source is required for a full run" >&2
    exit 2
  fi
  out="${out:-results}"
  models="${models:-models}"
  cache="$data/llvip256.npz"
  prepare_args=()
  classical_args=()
  detector_args=(--iterations 1500)
  run_args=(--ns 10 100 1000 --seeds 0 1 2 --steps 3000 --ks 1 2 4 8)
  report_args=()
  figures_args=()
fi

step() {
  echo "== $*"
  local started=$SECONDS
  "$@"
  echo "   done in $((SECONDS - started)) s"
}

for command in ir-restore-prepare ir-restore-classical ir-restore-detector \
  ir-restore-run ir-restore-report ir-restore-figures; do
  command -v "$command" > /dev/null || { echo "$command not found: run pip install -e . first" >&2; exit 1; }
done

if [ "$quick" = 1 ] && [ ! -e "$source_path" ]; then
  step python3 "$here/smoke_data.py" --out "$source_path"
fi

step ir-restore-prepare --source "$source_path" --output "$cache" ${prepare_args[@]+"${prepare_args[@]}"}
step ir-restore-classical --cache "$cache" --out "$out" ${classical_args[@]+"${classical_args[@]}"}
step ir-restore-detector --cache "$cache" --classical-choice "$out/classical_choice.json" \
  --out "$out" --model "$models/detector.pt" ${detector_args[@]+"${detector_args[@]}"}
step ir-restore-run --cache "$cache" --out "$out" --detector "$models/detector.pt" \
  --model-dir "$models" ${run_args[@]+"${run_args[@]}"}
step ir-restore-report --results "$out" ${report_args[@]+"${report_args[@]}"}
step ir-restore-figures --cache "$cache" --models "$models" --out "$out" ${figures_args[@]+"${figures_args[@]}"}

echo "done: tables in $out/tables.md, figures in $out"

#!/usr/bin/env bash
# Full experiment, end to end (run inside WSL):
#   extraction -> classical baselines (3 seeds) -> QLSTM (3 seeds) -> report
# Usage: bash run_all.sh [project_dir]      env: BACKBONE=mobilenet_v2|resnet50, QLSTM_THREADS=N
# Every step can be resumed: cached features and finished runs (summary.json) are skipped.
set -uo pipefail
source /root/qlstm-venv/bin/activate
cd "${1:-/mnt/d/project}"   # project dir (the script may be run from a copy elsewhere)
export PYTHONWARNINGS=ignore
BACKBONE="${BACKBONE:-mobilenet_v2}"
if [ "$BACKBONE" = "resnet50" ]; then CACHE=cache/celebdf; else CACHE="cache/celebdf_${BACKBONE}"; fi
SEEDS="0 1 2"

stamp() { echo "=== $(date '+%F %T') [$BACKBONE] $*"; }

stamp "feature extraction -> $CACHE"
python qlstm_deepfake.py extract --dataset celebdf --root data/Celeb-DF-v1 --cache "$CACHE" --frames 16 \
  --backbone "$BACKBONE" --splits-from cache/celebdf/splits.json || exit 1

stamp "cache check"
CACHE="$CACHE" python - <<'EOF'
import glob, json, os, torch
c = os.environ["CACHE"]
fs = glob.glob(f"{c}/features/*.pt")
sp = json.load(open(f"{c}/splits.json"))
need = sum(len(v) for v in sp.values())
shapes = {tuple(torch.load(f)["feat"].shape) for f in fs[:50]}
noface = sum(torch.load(f)["no_face_frames"] for f in fs)
print(f"cached {len(fs)}/{need} videos, shapes {shapes}, no-face frames {noface}/{len(fs) * 16}")
EOF

train() {  # model hidden seed
  local run="runs/$BACKBONE/$1_h$2_s$3"
  if [ -f "$run/summary.json" ]; then echo "skip $run (done)"; return; fi
  stamp "train $run"
  python qlstm_deepfake.py train --cache "$CACHE" --model "$1" --hidden "$2" --seed "$3" --out "$run"
}
report() { python qlstm_deepfake.py report --runs "runs/$BACKBONE" --out "results/$BACKBONE"; }

for s in $SEEDS; do
  train lstm 16 $s
  train lstm 6 $s      # parameter-matched to the QLSTM (~580 vs 501 temporal params)
  train gru 16 $s
done
report

for s in $SEEDS; do
  train qlstm 16 $s
  report               # refresh the table after every QLSTM seed
done

stamp "ALL DONE"

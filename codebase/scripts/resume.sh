#!/usr/bin/env bash
# Sequential pipeline (one GPU job at a time). Skips models that already exist.
set -e
PY=${PY:-../.venv/Scripts/python.exe}
cd "$(dirname "$0")/../src"
export PYTHONUNBUFFERED=1
for a in "base 1" "full 1" "base 2" "full 2"; do
  set -- $a
  [ -f ../checkpoints/conkeep_$1_s$2/model.pt ] || $PY -m ccc.train --variant $1 --seed $2
done
$PY -m ccc.evaluate --seeds 0,1,2 --n 300 --resume
$PY -m ccc.lam_sweep
$PY -m ccc.make_report ../results ../../overleaf
echo PIPELINE_DONE

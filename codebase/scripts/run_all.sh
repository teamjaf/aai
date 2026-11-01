#!/usr/bin/env bash
# Reproduce every number in the paper. Run from codebase/: bash scripts/run_all.sh
set -e
PY=${PY:-.venv/Scripts/python.exe}
cd src
$PY -m ccc.prepare_data ../data
for s in 0 1 2; do
  $PY -m ccc.train --variant base --seed $s
  $PY -m ccc.train --variant full --seed $s
done
$PY -m ccc.train --variant noemb --seed 0
$PY -m ccc.train --variant noweight --seed 0
$PY -m ccc.evaluate --seeds 0,1,2 --n 400
$PY -m ccc.lam_sweep
$PY -m ccc.make_report ../results ../../overleaf

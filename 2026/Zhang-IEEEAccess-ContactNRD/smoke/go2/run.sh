#!/usr/bin/env bash
# T2 smoke test, Go2 on sand: re-run the acceptance gate of the released NRD (FRESH-b) with the base policy in the
# loop, on the held-out lateral test windows, and compare with the released gate results.
#
#   python fetch.py --group t2-go2                      # 11 files, 78 MB, from HF uwsbel/NeDM @ ee97b73e
#   bash smoke/go2/run.sh DATA [NEDM_DIR]
#
# DATA     the fetch.py data folder (default of fetch.py: ./data)
# NEDM_DIR accepted for the common interface and not used: the Go2 code is in the HF code archives
#          (go2_sand_finetune/code/), not in the NeDM git repository, so nothing is cloned.
# Env:     PYTHON (default python; needs torch with CUDA and numpy), DEVICE (default cuda), STRICT=1 for a
#          bit-for-bit comparison of all 8,780 numbers.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ $# -ge 1 ] || { echo "usage: $0 DATA [NEDM_DIR]" >&2; exit 2; }
DATA=$(cd "$1" && pwd)
NEDM_DIR=${2:-}
[ -z "$NEDM_DIR" ] || echo "note: NEDM_DIR is not used by this test"
PY=${PYTHON:-python}
WORK=$HERE/../work/go2
CODE=$DATA/go2_sand_finetune/code
mkdir -p "$WORK"
for a in study_scripts_lateral_stuck_20261108 ppo_snapshot_8e08e2544f0d; do
  [ -f "$CODE/$a.tar.gz" ] || { echo "missing $CODE/$a.tar.gz (run: python fetch.py --group t2-go2)" >&2; exit 1; }
  [ -d "$WORK/$a" ] || tar xzf "$CODE/$a.tar.gz" -C "$WORK"
done
OUT=$WORK/out
rm -rf "$OUT"
start=$(date +%s)
OMP_NUM_THREADS=4 "$PY" -I "$HERE/gate_g2.py" --study "$WORK/study_scripts_lateral_stuck_20261108" \
  --src "$WORK/ppo_snapshot_8e08e2544f0d/src" --data "$DATA" --out "$OUT" --device "${DEVICE:-cuda}"
echo "gate re-run: $(( $(date +%s) - start )) s"
"$PY" -I "$HERE/compare.py" --data "$DATA" --out "$OUT" ${STRICT:+--strict}

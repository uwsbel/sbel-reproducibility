#!/usr/bin/env bash
# T2 smoke test, pick-and-place architecture study: the open-loop sealed test (3,050 scripted MuJoCo episodes,
# 2,000 in the 7 scored families) of the one-Transformer NRD with a trained linear path (label 1tlt, the 1T of
# Table tab:architecture), rerun on the GPU and compared with its record results/sealed_test_linmap_allsteps_stage2.json.
#
#   python fetch.py --fragment arch_pickplace --group t2-arch_pickplace      # 5 files, 380 MB
#   bash smoke/arch_pickplace/run.sh data [NEDM_DIR]
#
# DATA     the data folder of fetch.py (holds so101_pick_place/).
# NEDM_DIR a NeDM tree at the commit below (branch abl/pp-linmap-allsteps, not public). If it is not given, the
#          script extracts the released git archive of that commit,
#          so101_pick_place/arch_ablation/code/archives/NeDM_b780e6044c9d.tar.gz, into smoke/work/arch_pickplace/.
# PYTHON   interpreter with torch (CUDA) and numpy (default: python). OUT: output folder (default smoke/work/arch_pickplace/out).
set -euo pipefail

COMMIT=b780e6044c9d9e8b477c8cd963e2bbd83b4aa8e3    # abl/pp-linmap-allsteps: trained and scored the 1tlt NRD
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORK=$HERE/../work/arch_pickplace
[ $# -ge 1 ] || { echo "usage: $0 DATA [NEDM_DIR]" >&2; exit 2; }
DATA=$(cd "$1" && pwd)
PP=$DATA/so101_pick_place
A=$PP/arch_ablation
NEDM_DIR=${2:-${NEDM_DIR:-}}
PY=${PYTHON:-python}
OUT=${OUT:-$WORK/out}

for f in nrd_test/unified_data.npz nrd_test/system.json arch_ablation/nrd/1tlt_c1_s62/best.pt \
         arch_ablation/results/sealed_test_linmap_allsteps_stage2.json arch_ablation/code/archives/NeDM_b780e6044c9d.tar.gz; do
  [ -e "$PP/$f" ] || { echo "missing $PP/$f (run: python fetch.py --fragment arch_pickplace --group t2-arch_pickplace)" >&2; exit 1; }
done

if [ -z "$NEDM_DIR" ]; then
  NEDM_DIR=$WORK/NeDM_${COMMIT:0:12}
  if [ ! -d "$NEDM_DIR/src" ]; then
    rm -rf "$NEDM_DIR"
    mkdir -p "$WORK"
    tar xzf "$A/code/archives/NeDM_${COMMIT:0:12}.tar.gz" -C "$WORK"
  fi
fi

mkdir -p "$OUT"
cd "$NEDM_DIR"
start=$(date +%s)
PYTHONPATH=src "$PY" -P -m nedm.contact_nrd.arch_ablation.test --data "$PP/nrd_test" \
  --model 1tlt="$A/nrd/1tlt_c1_s62/best.pt" --output "$OUT/sealed_test_1tlt_rerun.json" > "$OUT/sealed_test_1tlt_rerun.txt"
echo "test run: $(( $(date +%s) - start )) s; log $OUT/sealed_test_1tlt_rerun.txt"
"$PY" "$HERE/compare.py" "$OUT/sealed_test_1tlt_rerun.json" "$A/results/sealed_test_linmap_allsteps_stage2.json" 1tlt

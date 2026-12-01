#!/usr/bin/env bash
# T2 smoke test of the dynamics module: open-loop test of the released NRDs (ball, pool, push-T; G1 with --with-g1)
# with nedm.contact_nrd.test of NeDM at the pinned commit, then compare.py against the test records.
#
#   python fetch.py --group t2-dynamics [--group t2-dynamics-g1] --data DATA
#   smoke/dynamics/run.sh [--with-g1] DATA [NEDM_DIR]
#
# DATA      folder filled by fetch.py (repository paths of uwsbel/NeDM)
# NEDM_DIR  NeDM source tree at commit $NEDM_COMMIT (optional; also read from the environment). Without it, the
#           src/ folder of that commit is fetched into smoke/work/ (sparse, about 4 MB).
# PY        Python with torch and numpy (environment variable; default: python)
# OUT       output folder (environment variable; default: smoke/work/dynamics)
set -euo pipefail

NEDM_COMMIT=facaeb67352833d0176c7e1b2d3b6bd1d9a854dc
NEDM_URL=https://github.com/uwsbel/NeDM.git
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python}"

WITH_G1=0
POS=()
for a in "$@"; do
  case "$a" in
    --with-g1) WITH_G1=1 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) POS+=("$a") ;;
  esac
done
[ "${#POS[@]}" -ge 1 ] || { sed -n '2,13p' "$0"; exit 2; }
DATA="$(cd "${POS[0]}" && pwd)"
NEDM_DIR="${POS[1]:-${NEDM_DIR:-}}"
OUT="${OUT:-$HERE/../work/dynamics}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

CASES=(bouncing_ball pool so101_push_t)
NEED=(contact_nrd/arch_ablation/so101_push_t/other_results/test_scores_so101_push_t_3t_s61.json
      so101_push_rl/nrd/rot_sc8_s61/best.pt)
for c in "${CASES[@]}"; do
  NEED+=(contact_nrd/$c/test/system.json contact_nrd/$c/test/unified_data.npz contact_nrd/$c/models/seed61.pt
         contact_nrd/$c/models/seed62.pt contact_nrd/$c/results/test_seed61_seed62.json)
done
if [ "$WITH_G1" = 1 ]; then
  CASES+=(g1_locomotion)
  NEED+=(contact_nrd/g1_locomotion/test/system.json contact_nrd/g1_locomotion/test/unified_data.npz
         contact_nrd/g1_locomotion/models/seed61.pt contact_nrd/g1_locomotion/models/seed62.pt
         contact_nrd/g1_locomotion/results/sealed_test_seed61_seed62.json)
fi
for f in "${NEED[@]}"; do
  [ -f "$DATA/$f" ] || { echo "missing $DATA/$f; run: python fetch.py --group t2-dynamics$([ "$WITH_G1" = 1 ] && echo ' --group t2-dynamics-g1') --data $DATA" >&2; exit 2; }
done

if [ -z "$NEDM_DIR" ]; then
  NEDM_DIR="$HERE/../work/NeDM-${NEDM_COMMIT:0:8}"
  if [ ! -f "$NEDM_DIR/src/nedm/contact_nrd/test.py" ]; then
    rm -rf "$NEDM_DIR"
    git init -q "$NEDM_DIR"
    git -C "$NEDM_DIR" remote add origin "$NEDM_URL"
    git -C "$NEDM_DIR" config core.sparseCheckout true
    echo "/src/" > "$NEDM_DIR/.git/info/sparse-checkout"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$NEDM_DIR" fetch -q --depth 1 --filter=blob:none origin "$NEDM_COMMIT"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$NEDM_DIR" -c advice.detachedHead=false checkout -q FETCH_HEAD
  fi
fi
NEDM_DIR="$(cd "$NEDM_DIR" && pwd)"
if git -C "$NEDM_DIR" rev-parse HEAD >/dev/null 2>&1; then
  HEAD_SHA="$(git -C "$NEDM_DIR" rev-parse HEAD)"
  [ "$HEAD_SHA" = "$NEDM_COMMIT" ] || echo "warning: $NEDM_DIR is at $HEAD_SHA, not $NEDM_COMMIT" >&2
fi
echo "NeDM: $NEDM_DIR"
echo "out:  $OUT"

nrd_test() {  # name, then the arguments of nedm.contact_nrd.test
  local name="$1"; shift
  local t0=$SECONDS
  PYTHONPATH="$NEDM_DIR/src" "$PY" -m nedm.contact_nrd.test "$@" > "$OUT/$name.out"
  echo "$name: $((SECONDS - t0)) s"
}

for c in "${CASES[@]}"; do
  d="$DATA/contact_nrd/$c"
  nrd_test "test_$c" --data "$d/test" --model "seed61=$d/models/seed61.pt" "seed62=$d/models/seed62.pt" \
    --output "$OUT/test_$c.json"
done
nrd_test test_so101_push_t_rot_sc8_s61 --data "$DATA/contact_nrd/so101_push_t/test" \
  --model "rot_sc8_s61=$DATA/so101_push_rl/nrd/rot_sc8_s61/best.pt" --output "$OUT/test_so101_push_t_rot_sc8_s61.json"

"$PY" "$HERE/compare.py" --data "$DATA" --out "$OUT" $([ "$WITH_G1" = 1 ] && echo --with-g1)

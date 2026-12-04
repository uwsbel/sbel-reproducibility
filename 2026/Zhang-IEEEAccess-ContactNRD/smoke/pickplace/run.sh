#!/usr/bin/env bash
# T2 smoke test, SO101 pick-and-place: the full open-loop NRD test (3,050 scripted MuJoCo episodes) of both released
# NRDs, base c0_s62 and policy c1_s62, rerun on the GPU and compared with results/nrd/sealed_test.json.
#
#   python fetch.py --group t2-pickplace      # 381 MB
#   bash smoke/pickplace/run.sh data [NEDM_DIR]
#
# DATA     the data folder of fetch.py (holds so101_pick_place/).
# NEDM_DIR a NeDM checkout at the base commit below with the code overlay extracted over it. If it is not given,
#          the script clones uwsbel/NeDM (src/ only) into smoke/work/pickplace/ and extracts the overlay from DATA.
# PYTHON   interpreter with torch (CUDA) and numpy (default: python). OUT: output folder (default smoke/work/pickplace/out).
set -euo pipefail

BASE=dacc64968c006340393f60e7f1e15a2b65fc4aa7        # NeDM main; so101_pick_place/release_manifest.json "base commit"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORK=$HERE/../work/pickplace
[ $# -ge 1 ] || { echo "usage: $0 DATA [NEDM_DIR]" >&2; exit 2; }
DATA=$(cd "$1" && pwd)
PP=$DATA/so101_pick_place
NEDM_DIR=${2:-${NEDM_DIR:-}}
PY=${PYTHON:-python}
OUT=${OUT:-$WORK/out}

for f in nrd_test/unified_data.npz nrd_test/system.json nrd/c0_s62/best.pt nrd/c1_s62/best.pt \
         results/nrd/sealed_test.json code/source.tar.gz; do
  [ -e "$PP/$f" ] || { echo "missing $PP/$f (run: python fetch.py --group t2-pickplace)" >&2; exit 1; }
done

if [ -z "$NEDM_DIR" ]; then
  NEDM_DIR=$WORK/NeDM-$BASE
  if [ ! -f "$NEDM_DIR/.overlay_done" ]; then
    rm -rf "$NEDM_DIR"
    mkdir -p "$WORK"
    git clone --quiet --filter=blob:none --sparse --no-checkout https://github.com/uwsbel/NeDM.git "$NEDM_DIR"
    git -C "$NEDM_DIR" sparse-checkout set src
    git -C "$NEDM_DIR" -c advice.detachedHead=false checkout --quiet "$BASE"
    # code overlay so101_pick_place/code/source.tar.gz (HF revision 6039542e): files under source/ go to the repo root
    tar xzf "$PP/code/source.tar.gz" -C "$NEDM_DIR" --strip-components=1
    touch "$NEDM_DIR/.overlay_done"
  fi
fi
[ "$(git -C "$NEDM_DIR" rev-parse HEAD 2>/dev/null || echo none)" = "$BASE" ] || \
  echo "note: $NEDM_DIR is not at $BASE (the test code nedm/contact_nrd/{test,data,model}.py must equal the base commit)" >&2

mkdir -p "$OUT"
cd "$NEDM_DIR"
start=$(date +%s)
PYTHONPATH=src "$PY" -P -m nedm.contact_nrd.test --data "$PP/nrd_test" \
  --model c1_s62="$PP/nrd/c1_s62/best.pt" c0_s62="$PP/nrd/c0_s62/best.pt" \
  --output "$OUT/sealed_test_rerun.json" > "$OUT/sealed_test_rerun.txt"
echo "test run: $(( $(date +%s) - start )) s; log $OUT/sealed_test_rerun.txt"
"$PY" "$HERE/compare.py" "$OUT/sealed_test_rerun.json" "$PP/results/nrd/sealed_test.json" "$PP/nrd_test/system.json"

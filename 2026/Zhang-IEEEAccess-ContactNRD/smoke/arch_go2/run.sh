#!/usr/bin/env bash
# T2 smoke test arch_go2: open-loop base-position error of the released Go2 3T NRD (FRESH-b, seed 62) and of the
# 1T seed-62 NRD on the 245 lateral-hold validation windows, compared with horizon4s_errors.json.
#
#   python fetch.py --group t2-arch_go2 --data DATA        # 361 MB
#   bash smoke/arch_go2/run.sh DATA [CODE_DIR]
#
# CODE_DIR: an unpacked tree of branch abl/go2-arch (commit 564680b) of the Go2 NRD code. When it is not given, the
# archive that fetch.py downloaded (code/go2nrd_abl-go2-arch_564680b.tar.gz) is unpacked into smoke/work/arch_go2/.
# This test does not use the uwsbel/NeDM GitHub code: the Go2 NRD code is not in it.
# PYTHON: a Python with torch (CUDA) and numpy, e.g. the env of smoke/arch_go2/README.md (default: python).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ $# -ge 1 ] || { echo "usage: $0 DATA [CODE_DIR]" >&2; exit 2; }
DATA="$(cd "$1" && pwd)"
PY="${PYTHON:-python}"
WORK="$HERE/../work/arch_go2"
NAME=go2nrd_abl-go2-arch_564680b
mkdir -p "$WORK"
if [ $# -ge 2 ]; then
  CODE="$(cd "$2" && pwd)"
else
  CODE="$WORK/$NAME"
  if [ ! -d "$CODE" ]; then
    tar -xzf "$DATA/go2_sand_finetune/arch_ablation/code/$NAME.tar.gz" -C "$WORK"
  fi
fi
OUT="$WORK/out"
mkdir -p "$OUT"
start=$(date +%s)
"$PY" -I "$HERE/horizon_smoke.py" --data "$DATA" --code "$CODE" --out "$OUT/horizon_smoke.json" \
  --labels FRESH-b go2_1t_s62
echo "rollouts: $(( $(date +%s) - start )) s"
"$PY" -I "$HERE/compare.py" --data "$DATA" --result "$OUT/horizon_smoke.json"

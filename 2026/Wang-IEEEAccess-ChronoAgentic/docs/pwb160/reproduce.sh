#!/bin/bash
# All 160 PWB160 tasks with the full pipeline (the ablation's `full` arm and its pinned config). It only generates:
# scoring the videos is a separate step (docs/ablation_tiered/evaluate.py).
#
#   docs/pwb160/reproduce.sh            the batch, JOBS=8 runs at a time, prefix pwb160full
#   docs/pwb160/reproduce.sh status     how far it is, from another terminal while it runs
#   watch -n 60 docs/pwb160/reproduce.sh status
#   JOBS=12 PREFIX=pwb160b docs/pwb160/reproduce.sh
#
# The batch prints one line per finished run ([done/total] name: status, cost, minutes) and
# appends everything it prints to .runtime/PREFIX/batch.log. `status` counts the finished runs
# by status, lists the runs in progress (minutes, iterations, cost so far), the money spent and
# a rough time left, and the GPU's last sample.
#
# A run spends most of its time waiting on model calls (about 85% of the wall time in the abl40
# full arm); the simulation and Blender take the GPU for about 5 of its 30 minutes, and Chrono
# steps on one CPU thread. So runs go in parallel, longest expected first (tasks.csv is sorted
# by expected_min: the abl40 full-arm wall time where there is one, else an older pipeline's,
# capped at the 4 h run limit), so no long run is left alone at the end. GPU and CPU load are
# sampled every 30 s into .runtime/PREFIX/gpu.csv and cpu.log.
#
# Needs a GPU (CHRONO_AGENTIC_GPU), Blender (CHRONO_AGENTIC_BLENDER) and the Claude CLI. It
# resumes: finished runs are kept; Ctrl-C stops the runs in progress, and they are redone from
# the start next time.
set -eo pipefail
cd "$(dirname "$0")/../.."
export CHRONO_AGENTIC_GPU="${CHRONO_AGENTIC_GPU:-0}"
export CHRONO_AGENTIC_BLENDER="${CHRONO_AGENTIC_BLENDER:-$PWD/.runtime/blender-4.5.3/blender}"
PYTHON=$(python3 -c 'import json; print(json.load(open(".runtime/capabilities.json"))["python"])')
PREFIX="${PREFIX:-pwb160full}"
JOBS="${JOBS:-8}"
BATCH=(--table docs/pwb160/tasks.csv --prefix "$PREFIX" --arms full --jobs "$JOBS")
LOGS=".runtime/$PREFIX"

if [ "$1" = status ]; then
    "$PYTHON" docs/ablation_tiered/ablation.py status "${BATCH[@]}"
    [ -s "$LOGS/gpu.csv" ] && echo "  GPU: $(tail -1 "$LOGS/gpu.csv")"
    exit 0
fi

mkdir -p "$LOGS"
nvidia-smi -i "$CHRONO_AGENTIC_GPU" --query-gpu=timestamp,utilization.gpu,memory.used,memory.total \
    --format=csv -l 30 >> "$LOGS/gpu.csv" &
GPU_LOG=$!
vmstat -t 30 >> "$LOGS/cpu.log" &
CPU_LOG=$!
trap 'kill $GPU_LOG $CPU_LOG 2>/dev/null' EXIT

"$PYTHON" -u docs/ablation_tiered/ablation.py run --file-order "${BATCH[@]}" 2>&1 | tee -a "$LOGS/batch.log"

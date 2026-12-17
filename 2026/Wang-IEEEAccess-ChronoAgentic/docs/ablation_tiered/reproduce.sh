#!/bin/sh
# The whole ablation: three arms on the 40 tasks of tasks.csv, then four scorings by gpt-4o-mini.
# Needs a GPU (CHRONO_AGENTIC_GPU), Blender (CHRONO_AGENTIC_BLENDER), the Claude CLI and OPENAI_API_KEY.
# Every step resumes: finished runs and stored judgments are kept.
set -e
cd "$(dirname "$0")/../.."
export CHRONO_AGENTIC_GPU="${CHRONO_AGENTIC_GPU:-0}"
export CHRONO_AGENTIC_BLENDER="${CHRONO_AGENTIC_BLENDER:-$PWD/.runtime/blender-4.5.3/blender}"
PYTHON=$(python3 -c 'import json; print(json.load(open(".runtime/capabilities.json"))["python"])')

"$PYTHON" -u docs/ablation_tiered/ablation.py run --prefix abl40 --arms full noknow single --repeats 1
for k in 1 2 3 4; do
    "$PYTHON" -u docs/ablation_tiered/evaluate.py --dir outputs/abl40 --scoring "$k" --run
done

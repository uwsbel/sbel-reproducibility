# Canonical run environment for the chrono-agentic pipeline.
# Bash-internal environment adapter. Public entry point (works from bash/zsh):
#   python3 -m scripts.services --help
# CHRONO_HOME and CHRONO_PY are supplied by runtime.py from the user's
# capability report. Source before conda activation, never inside its child.

# --- repo root (derived from this file's location) ---
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"
export REPO_ROOT

: "${CHRONO_HOME:?Use the selected-runtime CLI; CHRONO_HOME is required}"
: "${CHRONO_PY:?Use the selected-runtime CLI; CHRONO_PY is required}"

# --- clear any leaked PYTHONPATH from an incompatible source build ---
unset PYTHONPATH

# --- ROS 2 (C++ rcl/rmw + rclpy) + chrono_ros_interfaces overlay ---
# Harmless for non-ROS demos; required for sensros / vehros / handler.
# `|| true` on every source: these return nonzero when absent, which would abort a
# caller running under `set -e` on a box with no ROS installed.
if [ -f "/opt/ros/${CHRONO_ROS_DISTRO:-jazzy}/setup.bash" ]; then
  source "/opt/ros/${CHRONO_ROS_DISTRO:-jazzy}/setup.bash" 2>/dev/null || true
fi
# py3.12 rclpy overlay — only for distros whose python isn't 3.12. On 24.04 + jazzy
# ROS is already python 3.12, matching the conda env, so leave ROS_PY312_WS unset.
if [ -n "${ROS_PY312_WS:-}" ] && [ -f "$ROS_PY312_WS/install/setup.bash" ]; then
  source "$ROS_PY312_WS/install/setup.bash" 2>/dev/null || true
fi
# chrono_ros_interfaces typesupport (FastRTPS) — required for vehros/sensros/handler;
# without it ROS handlers crash with "could not create subscription: invalid allocator".
if [ -f "${CHRONO_ROS_WS:-$HOME/chrono_ros_ws}/install/setup.bash" ]; then
  source "${CHRONO_ROS_WS:-$HOME/chrono_ros_ws}/install/setup.bash" 2>/dev/null || true
fi

# --- PyChrono environment takes precedence over everything ---
export CHRONO_HOME
if [ -d "$CHRONO_HOME/bin/pychrono" ]; then
  export PYTHONPATH="$CHRONO_HOME/bin${PYTHONPATH:+:$PYTHONPATH}"
fi
if [ "$(uname -s)" = Linux ]; then
  export LD_LIBRARY_PATH="$CHRONO_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  if [ -d "${CUDA_HOME:-/usr/local/cuda}/lib64" ]; then
    export LD_LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda}/lib64:$LD_LIBRARY_PATH"
  fi
fi

# --- the interpreter to run sims with ---
export CHRONO_PY

# --- ffmpeg for postprocessing ---
# prefer the env's own ffmpeg — a fresh headless shell may not have one on PATH
export CHRONO_FFMPEG="${CHRONO_FFMPEG:-$([ -x "$CHRONO_HOME/bin/ffmpeg" ] && echo "$CHRONO_HOME/bin/ffmpeg" || command -v ffmpeg || echo ffmpeg)}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER:-chrono}}"

# --- hard check: FAIL if the Chrono build can't be found at CHRONO_HOME ---
# `return`, not `exit`: this file is sourced, so `exit` would kill the caller's
# (possibly interactive) shell. A nonzero return makes `source ... && "$CHRONO_PY" ...`
# stop instead of running against a placeholder/missing build.
if [ ! -d "$CHRONO_HOME/bin/pychrono" ] && [ ! -d "$CHRONO_HOME/lib" ]; then
  echo "scripts/runtime/chrono_env.sh: FAIL: CHRONO_HOME='$CHRONO_HOME' has no bin/pychrono or lib/ —" \
       "set CHRONO_HOME and CHRONO_PY to your PyChrono install (see README.md)." >&2
  return 1
fi

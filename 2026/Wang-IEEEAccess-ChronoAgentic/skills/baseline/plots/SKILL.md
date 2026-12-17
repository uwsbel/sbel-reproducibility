---
name: plots
description: >
  Own the physics output profile: machines without a working sensor renderer (no
  NVIDIA GPU/OptiX, no Metal build) run physics only and deliver numeric data plus
  diagrams instead of camera video. Use whenever the plan declares
  `visualization: mode: plots` or the capability report says `output_profile: physics`.
metadata:
  compatibility: "pychrono 10.0"
  domain: vis
  tier: baseline
  set: skills
---

# Skill: plots (physics output profile)

## When it applies

`.runtime/capabilities.json` records `output_profile`. `render` means sensor-camera
video (`baseline/render`). `physics` means the selected runtime has no verified
renderer, so every run is camera-free and its deliverable is numeric data plus
diagrams. The plan declares the same choice with `visualization: mode: plots`, and the
controller refuses a launch whose plan mode and runtime profile disagree.

## Simulation structure

- Construct no `ChSensorManager`, `ChCameraSensor`, Irrlicht or VSG object, and do not
  import `pychrono.sensor`. The controller rejects sensor code in this profile.
- Keep the physics-first protocol: `# pipeline-protocol: physics-first-v1`, the literal
  `PIPELINE_PHYSICS_EVIDENCE_PATHS` tuple and `physics_ready(...)` after the solve and
  after every evidence file is closed. Do **not** call `first_frame_done`: there is no
  frame barrier. After `physics_ready` returns, finish and exit normally.
- Write a numeric CSV with a header row, one column per channel and a time column named
  `time` (or `t` / `time_s`). Sample at a rate that resolves the requested behaviour;
  `simulation_data.csv` is the conventional name. Every channel a declared plot names
  must exist in its CSV with finite numeric values.
- Keep the loop time-bounded: `while sys.GetChTime() < time_end: sys.DoStepDynamics(dt)`.

## Diagrams

The controller draws the diagrams after the worker exits; the simulation does not
call matplotlib for review output.

- Every declared `visualization.plots` entry becomes `plots/<name>.png`:
  `{name, y, csv?, x?, title?, xlabel?, ylabel?}` where `y` is one column or a list
  plotted on shared axes, `csv` defaults to `simulation_data.csv` and `x` defaults
  to the time column.
- Each top-level CSV also gets `plots/overview_<csv>.png`, with one panel per numeric
  channel (first 12 channels).
- A user-requested figure that these declarations cannot express (phase portraits,
  spatial trajectories, histograms) may be saved by the simulation itself into
  `plots/<name>.png` as deliverable core. Saved figures are reviewed with the rest.

Declare plots that make each objective checkable from the image alone: the quantity,
its units in `ylabel`, and the window where the event happens. For example, a falling
body declares its height and vertical velocity; a pendulum declares its angle and its
energy drift; a vehicle declares speed, the path's x/y components and wheel slip.

## Review

Physics review is unchanged and numeric. The visual stage reviews the bound diagrams
(Gemini observations plus an independent reviewer) instead of video. The diagram
review judges whether the curves show the requested behaviour, not the scene's
appearance. Arrangement (first-frame) review does not run because there is no camera.

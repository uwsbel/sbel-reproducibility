# Optional sensor/recording integration recipes

`docs/pipeline/bridge.md` owns the public bridge ABI and cache protocol;
`docs/pipeline/accept.md` owns instrumentation stripping. This reference shows
PyChrono integration choices for skill-enabled CODE, not additional controller
source-shape requirements. Camera construction belongs to render/sensor owners.

Keep a portable core output such as `sensor_dir = "cam/main"`, then use
`sensor_dir = rec.frame_dir("main", fps=camera_fps)  # review-only` for the run.
Pass that same directory to the sensor save filter and frame barrier.
Keep sensor setup, requested save/access filters and the normal time-bounded loop
in core. Wrap a manager for instrumentation only after its setup is complete.

## Defer rigid rendering until approval

For fixed-topology rigid bodies,
  stationary lights and rigid-body-mounted cameras, use this opt-in replacement
  **after all bodies (including camera rigs) are constructed**:

```python
PIPELINE_PHYSICS_CACHE_PATHS = ("rigid_snapshots.npz",)  # review-only
manager = rec.gate_manager(manager, system=sys, fps=camera_fps, defer=True)  # review-only
```

  The ordinary loop records body transforms at camera cadence without rendering
  or changing physical state. After closed CSVs and `physics_ready` approval,
  `first_frame_done` renders the first snapshot, waits for arrangement approval,
  then renders the remaining snapshots and restores the final body poses/time.
  It never calls a dynamics step. Set each participating camera's lag and collection
  window to zero, and declare the same rate in `frame_dir(..., fps=camera_fps)`.
  All deferred managers share one system/rate. A top-down-only manager uses
  `defer=True, still=True` and participates in the same frame barrier; wrap both
  managers only after the last rig is added. This bridge is instrumentation and
  strips away to the normal public-API loop.

  The bridge records body names/fixed flags once alongside those existing poses.
  REVIEW uses that cache for the all-body motion sweep; do not copy its analysis
  into `simulation.py` or add duplicate diagnostic exports. Data ownership and
  the limits of camera-cadence evidence are in
  the run's `telemetry.npz` (recorded automatically by the controller).

  Do not use this transform-only adapter for FEA, FSI/SPH, changing meshes,
  particle populations, moving lights or independently animated camera offsets:
  those require the owning feature's full visual-state replay. The plain
  `gate_manager(manager)` compatibility form does not defer production rendering.
  A barrier placed after an eagerly rendered loop therefore saves no render time.
  Cross-iteration physics reuse additionally requires the explicit cached protocol
  and complete skip-solve branch in `docs/pipeline/bridge.md`; the opt-in alone does not enable it.


For the indoor one-shot sensor and inventory construction recipe, use
[indoor_codegen.md](indoor_codegen.md). Its public requirement is the bound actual
inventory and top-down evidence, not a particular source-code pattern.

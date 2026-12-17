---
name: sensor-manager
description: >-
  Create ChSensorManager, configure camera-scene lighting/background, and attach
  sensor output chains. Use for camera, lidar, GPS or IMU manager setup; camera
  construction, render loops and controller video assembly have separate owners.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: sens
  tier: feature
  set: skills
---

# Skill: Sensor Manager

Owns manager creation, scene lighting/background and non-camera sensor routing.
[Render](../../../baseline/render/SKILL.md) owns backend/window policy and loop
selection; [camera](../camera/SKILL.md) owns camera poses and filter ordering.

## Fast path

1. Create `manager = sens.ChSensorManager(physical_system)` before its sensors.
2. Configure the planned camera lighting/background. Non-imaging sensors need no
   lights themselves; a scene's review camera still does. Read only the applicable
   [lighting](reference/lighting.md) section.
3. Push all planned filters, then call `manager.AddSensor(sensor)`. Use one manager
   per camera; duplicate the planned lighting/background across camera managers.
4. Pump each active `manager.Update()` once per physics step. Use the physics
   owner's [loop variant](../../../baseline/render/reference/loop_variants.md);
   wrapper `Advance` and an extra `DoStepDynamics` must not double-step a system.
5. Emit sensor outputs. The controller assembles camera frames and cleans up
   transient raw frames; do not call a video assembler from `simulation.py`.
   [Public bridge](../../../../docs/pipeline/bridge.md) owns that lifecycle.

## Required sensor outputs

- N requested outputs produce N distinct save streams at the right positions in
  the filter chains. Camera PNGs use `ChFilterSave`; lidar point clouds use
  `ChFilterSavePtCloud`, not `ChFilterSave`. Camera filter examples are owned by
  [camera](../camera/SKILL.md); lidar/GPS/IMU recipes by
  [non-camera sensors](reference/lidar_gps_imu.md).
- Requested sensor save/access filters are deliverable core. Use
  [code style](../../../baseline/code_style/SKILL.md) for instrumentation boundaries;
  its indoor QA camera exception does not strip requested sensor outputs.
- Preserve every planned noise model, rate, lag, exposure/collection window,
  offset pose and save/access filter. Check components explicitly before ACCEPT:
  the deliverable checker only warns on some missing chains.
- Guard host-buffer reads with `HasData()`; the same rule applies to camera,
  lidar, GPS and IMU buffers. Keep planned access reads as sensor output.
- Do not add `ChFilterVisualize*` to headless runs. For a large point-cloud ROS
  stream, read the [ROS owner](../../ros/SKILL.md) before selecting `POINT_CLOUD2`;
  that handler has a documented large-cloud crash.

## Allowed API (concise)

- `sens.ChSensorManager(physical_system)`; `manager.AddSensor(sensor)` after filters;
  `manager.Update()` once per physics step.
- `manager.scene.AddPointLight(ChVector3f, ChColor, max_range, const_color)`:
  the third argument is range in metres, not intensity; `const_color=True` is the
  default and disables distance attenuation. Use the planned physical range,
  `const_color=False` when attenuation is required, and solve exposure without
  treating range and color gain as independent attenuation-shape controls.
- `AddRectangleLight(ChVector3f, ChColor, float, ChVector3f, ChVector3f)` replaces
  9.0.x `AddAreaLight`; optional directional/spot APIs require verified bindings.
- `SetAmbientLight`, `Background.color_zenith` and `Background.color_horizon` take
  `ChVector3f`; light colors take `ChColor`. Set background mode explicitly.
- Non-camera classes include `ChLidarSensor`, `ChGPSSensor`,
  `ChAccelerometerSensor` and `ChNoiseNone`; read the applicable constructor recipe
  instead of inferring one from camera arguments.

## Conditional references

- [Lighting](reference/lighting.md): point/area setup, optional APIs, dark scenes,
  camera-side mirroring, ghost/multiple shadows, attenuation and background types.
- [Lidar/GPS/IMU](reference/lidar_gps_imu.md): constructors, noise and output chains.
- [API contract](reference/api.md): complete class/method list and manager example.
- [Canonical demos](reference/canonical.md): parameters only when reproducing those
  demos; the approved plan continues to own scenario values.

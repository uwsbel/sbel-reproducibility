---
name: camera
description: Build ChCameraSensor body-frame poses, output filter chains and buffer access. Use for RGB/grayscale cameras, requested viewpoints, or indoor top-down construction; render policy and scene lighting belong to their own skills.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: sens
  tier: feature
  set: skills
---

# Skill: Camera Sensor

Owns camera construction, mounting, filters and host buffer access. Rendering policy
and backend selection belong to [render](../../../baseline/render/SKILL.md);
scene lighting belongs to [manager](../manager/SKILL.md). Implement the approved
camera rows and requested outputs without adding a default camera layout.

## Fast path

1. Obtain mount, pose, capture FPS, resolution, horizontal FOV and output streams
   from the plan. Camera side/subject dimensions remain user-owned parameters.
2. For a body-mounted sensor, attach to the real protagonist body and express the
   offset in its local frame. For a declared world-frame view, use a fixed rig at
   the world origin or transform the complete pose into the chosen mount's frame.
3. Create one camera per manager, push all filters, then call `AddSensor`.
   The RGB-only construction is below; `offset_pose` and scalar values come from
   the plan, and manager lighting is already configured:

   ```python
   cam = sens.ChCameraSensor(mount_body, camera_fps, offset_pose,
                            image_width, image_height, horizontal_fov)
   cam.SetName(camera_name)
   cam.SetLag(0)
   cam.SetCollectionWindow(0)
   cam.PushFilter(sens.ChFilterRGBA8Access())
   cam.PushFilter(sens.ChFilterSave(f"cam/{camera_name}/"))
   manager.AddSensor(cam)
   ```

   The six-argument constructor defaults to pinhole. For a nondefault lens or
   additional constructor options, read the
   [10.0 camera delta](../../../baseline/pipeline/reference/pychrono_10_deltas.md)
   and verify uncertain bindings in the report-selected runtime.
4. Pump `manager.Update()` once per physics step using the physics owner's
   [loop form](../../../baseline/render/reference/loop_variants.md). The camera's
   `update_rate` is physical capture FPS, never `1 / time_step`.

## Core rules

- **Mount coordinates are local.** A translated or rotated mount transforms both
  offset position and orientation. Subtracting its position is sufficient only
  for an unrotated mount; otherwise apply the inverse rigid transform. Never pick
  `sys.GetBodies()[0]` merely because it is available. A fixed origin rig is valid
  for an explicitly world-frame view; a requested onboard sensor rides the real body.
- **One stream per requested output.** `ChFilterSave` snapshots the buffer at its
  position in the chain. Save before grayscale for RGB, after grayscale for gray;
  give every output and every camera a distinct subdirectory. Apply planned noise,
  resize and access filters in the required order; the
  [multi-output recipe](reference/filter_outputs.md) contains the complete chain.
- **Save paths are relative.** An absolute path loses its leading slash inside
  `ChFilterSave` and silently creates a stray tree. For a controller directory use
  `os.path.relpath(rec.frame_dir(camera_name))`. Ordinary camera output uses
  `cam/<name>/`, resolved in the simulation's working directory.
- **Requested/record cameras and their save/access filters are deliverable core.**
  Keep them untagged; the controller assembles videos outside the simulation. The
  indoor arrangement camera below is review-only. Use
  [code style](../../../baseline/code_style/SKILL.md) for strip boundaries.
- **Guard host-buffer access.** A sensor has no data before its first tick:

  ```python
  buf = cam.GetMostRecentRGBA8Buffer()
  if buf.HasData():
      rgba = buf.GetRGBA8Data()
  ```

  Access is sensor output and remains deliverable core. RGBA8 is bottom-up: flip
  rows and drop alpha for RGB; a pixel witness at row `v` reads `H - 1 - v`.
  [Capture integration](../../../baseline/render/reference/capture_protocol_notes.md)
  owns save/playback cadence and fixed-camera limitations;
  `docs/pipeline/bridge.md` owns controller frame ordering.
- Keep the complete planned rate, lag, collection window, noise model, offset pose
  and filters. The zero-lag/zero-window recipe above is required for deferred rigid
  replay; a requested nonzero sensor latency/exposure needs the compatible replay
  path rather than silently deleting that requested behavior.
- Never add `ChFilterVisualize*` to headless recording. It is a live preview and
  crashes beside an Irrlicht GL window. See render policy for explicit overrides.
- Visual geometry does not need collision merely to render. For invisible bodies,
  missing box materials or unsupported shapes, use
  [OptiX visual constraints](../../../baseline/render/reference/optix_constraints.md).
  Keep real collision requirements owned by the physics scene.

## Indoor arrangement top-down

Every indoor plan declares exactly one `top_down` first-frame arrangement still,
with near-nadir pose, explicit horizontal up vector and full layout coverage with
5% edge margin. With an opaque ceiling it stays below the inner face, or uses the
plan's open/cutaway top.

Use a dedicated manager with the same scene lighting and the
[canonical indoor bridge](../../../baseline/code_style/reference/indoor_codegen.md).
The entire bridge is review-only, participates in the same first-frame barrier,
and stops after `rec.frame_available(top_down_dir)`. Its output is
`cam/first_frame_top_down.png`; no top-down MP4, separate physics pass or legacy
`sim_recording.add_topdown` call. A separately requested top-down record sensor
remains a deliverable camera row and does not replace this QA still.

## Conditional references

- [Filter outputs](reference/filter_outputs.md): grayscale, resized R8 or multiple
  requested output streams.
- [Orientation/noise](reference/orientation_noise.md): camera rotation and optional
  camera noise filters.
- [Multiple viewpoints](reference/multi_camera.md): independently declared camera
  rows, one manager per camera and a supplied `step_context.step_cameras` input.
- [Static/enclosed layouts](reference/static_layouts.md): an explicitly selected
  cardinal layout or wall/ceiling occlusion; never an automatic camera-count override.
- [API contract](reference/api.md): allowed camera/filter classes.
- [Canonical demo parameters](../manager/reference/canonical.md): only when
  reproducing one of those demos; never overwrite the approved plan with its examples.

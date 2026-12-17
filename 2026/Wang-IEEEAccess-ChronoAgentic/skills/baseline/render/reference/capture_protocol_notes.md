# Sensor capture integration knowledge

Public capture directories, rates, barriers and output lifetime are specified in
`docs/pipeline/bridge.md`. These implementation lessons are optional render
knowledge, not controller construction requirements.


- Headless `ChCameraSensor` + `ChFilterSave` is the renderer. No Irrlicht window.
- Match sensor update rate and assembly FPS; call `manager.Update()` every physics
  step. Choose a capture interval that is an integer number of steps when possible.
- Frame filenames are not trusted lexically. Postprocessing orders by capture time,
  using a numeric order only when it agrees.
- Avoid two video cameras on one manager update when the backend produces periodic
  corruption; use a chassis-mounted main camera and a one-shot QA still where needed.
- A fixed-world OptiX video camera can alternate poses on affected builds. Prefer a
  moving-body mount or a still; do not hide physics defects with video repair.
- Sanity check `frame_count / fps` against simulated duration. A mismatched assembly
  rate makes correct motion look too fast or slow.
- **Capture rate is explicit.** Pass the camera's rate to
  `rec.frame_dir("main", fps=camera_fps)` and use the same rate for `ChCameraSensor`.
  The postprocessor reads that declaration for each camera. Legacy recordings
  without a rate marker fall back to 30 fps; do not assume the plan is consulted
  automatically. Verify encoded frame count, rate and duration against the plan.

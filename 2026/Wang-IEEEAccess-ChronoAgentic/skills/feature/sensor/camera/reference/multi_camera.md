# Multiple plan-declared camera viewpoints

Read when the plan requires multiple views. [Camera](../SKILL.md) owns the
constructor, local/world mount conversion, output filters and capture rate; do not
copy a second constructor recipe here.

## Construction

Build one `ChCameraSensor` and one `ChSensorManager` for each declared record
camera. Give each manager the planned lights/background and each output a distinct
relative `ChFilterSave` subdirectory. Two cameras rendering in the same OptiX
manager/update slot can corrupt the image. Pump every active record manager once
per physics step using the selected physics owner's loop.

If the input explicitly supplies `step_context.json` with a `step_cameras` list
of `{position, target, up}`, resolve that file relative to `Path(__file__).resolve().parent`.
Do not create an additional config-file dependency merely to reproduce the plan's
inline rows. World-frame entries can use a fixed origin rig; onboard cameras use
the real chassis/body and a local offset. Apply the plan's target and up vector,
including an explicit horizontal up vector for a nadir shot.

For multiple views, use complementary viewing directions when the plan leaves
that choice open; do not replace declared cameras with arbitrary zoom variants.
A tracking view can hide the scored motion, so check the projected trajectory as
well as frame containment. Fixed-world video jitter and cadence are owned by
[capture integration](../../../../baseline/render/reference/capture_protocol_notes.md).

## Indoor QA still

The mandatory indoor `top_down` still is separate from the permanent record-manager
list. Use the [indoor bridge](../../../../baseline/code_style/reference/indoor_codegen.md):
its dedicated manager is updated only until the still is available and participates
in the same first-frame barrier. It creates no MP4 or second physics pass.

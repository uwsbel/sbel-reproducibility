Part of the camera skill — read when you need the full allowed-class list and the required-in-generated-code contract for an RGB camera sensor.

## API Contract

allowed_classes:
- sens.ChCameraSensor
- sens.ChFilterSave
- sens.ChFilterRGBA8Access
- sens.ChFilterGrayscale
- sens.ChFilterImageResize
- sens.ChFilterR8Access
- sens.ChFilterCameraNoiseConstNormal
- sens.ChFilterCameraNoisePixDep
- chrono.ChFramed
- chrono.QuatFromAngleAxis

required_in_generated_code:
- Follow [camera construction and core rules](../SKILL.md) for local poses, capture FPS, zero-lag deferred replay, filter order, relative paths and deliverable output.
- Follow the selected physics owner's [loop variant](../../../../baseline/render/reference/loop_variants.md); pump the manager once per physics step without double-stepping a wrapper system.
- Follow the [indoor bridge](../../../../baseline/code_style/reference/indoor_codegen.md) for the review-only top-down still when applicable.

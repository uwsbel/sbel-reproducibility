Part of the camera skill — read when the plan asks for sensor noise, or when you need the exact `offset_pose` / `QuatFromAngleAxis` orientation idiom for a body-attached camera.

## Optional camera noise

The ground truth optionally inserts a noise filter early in the chain (before
the access/save filters). Add ONE only if the plan asks for sensor noise:

```python
cam.PushFilter(sens.ChFilterCameraNoiseConstNormal(0.0, 0.02))  # constant-normal noise (mean, stdev)
# or:
cam.PushFilter(sens.ChFilterCameraNoisePixDep(0.02, 0.03))      # pixel-dependent noise
```

## Orientation: offset_pose with QuatFromAngleAxis

The 9.0.0-era truth orients the camera with an offset pose built from
`QuatFromAngleAxis` on the attach body, not a look-at quaternion:

```python
offset_pose = chrono.ChFramed(
    chrono.ChVector3d(-5, 0, 2),                              # position offset in the body frame
    chrono.QuatFromAngleAxis(angle, chrono.ChVector3d(0, 1, 0)) # angle (rad) about the given axis
)
```

`QuatFromAngleAxis(angle, axis)` returns the quaternion of a rotation by `angle`
radians about `axis`; pick the axis/angle that aims the camera's local +X
(its viewing direction) toward the subject. Prefer this idiom; do NOT use the
`QuatFromVec2Vec` "look-at" form (it does not appear in the 9.0.0-era truth).

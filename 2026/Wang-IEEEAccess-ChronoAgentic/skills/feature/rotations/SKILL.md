---
name: rotations
description: Build and read body/joint rotations in PyChrono. Use for any nontrivial orientation — axis-angle, Euler/Cardan composition, or laying gears and bodies into a plane. Triggers on QuatFromAngleX/Y/Z, QuatFromAngleAxis, SetFromAngleAxis, QUNIT, or reading orientation via GetRot/GetCardanAnglesXYZ.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: mbs
  tier: feature
  set: skills
---

# Skill: Rotations — Quaternion API in PyChrono

## Fast path

```python
# Identity (no rotation):
q = chrono.QUNIT

# From angle and axis:
q = chrono.QuatFromAngleAxis(angle_rad, chrono.VECT_Z)

# Compose Euler/Cardan XYZ (apply X, then Y, then Z):
q = chrono.QuatFromAngleX(ax) * chrono.QuatFromAngleY(ay) * chrono.QuatFromAngleZ(az)

# Lay a body into a plane / set orientation:
body.SetRot(chrono.QuatFromAngleAxis(chrono.CH_PI / 2, chrono.VECT_Z))
```

Construct rotations from angles/axes; don't hand-write quaternion components.

## Creating Quaternions

```python
# From angle and axis (free function — returns a new quaternion):
q = chrono.QuatFromAngleAxis(angle_rad, chrono.VECT_Z)
q = chrono.QuatFromAngleAxis(angle_rad, chrono.ChVector3d(0, 0, 1))

# From angle and axis (instance method — mutates existing quaternion in-place):
q = chrono.ChQuaterniond()
q.SetFromAngleAxis(angle_rad, chrono.ChVector3d(0, 1, 0))

# Identity (no rotation):
q = chrono.QUNIT

# From Euler angles XYZ:
q = chrono.QuatFromAngleX(ax) * chrono.QuatFromAngleY(ay) * chrono.QuatFromAngleZ(az)
```

## Core rules

- **Scalar-first storage**: `q.e0` is the scalar (w) part; `q.e1/e2/e3` are x/y/z.
- **Do NOT use** `q.w`, `q.x`, `q.y`, `q.z`, or `q.GetW/GetX/GetY/GetZ()` — none
  of these exist in PyChrono (they raise `AttributeError`). Access components via
  `e0..e3`, and read Euler angles via `GetCardanAnglesXYZ()` (returns a
  `ChVector3d` of `[ax, ay, az]` in radians).
- **Build, don't hand-write**: create rotations with `QuatFromAngle{X,Y,Z}` /
  `QuatFromAngleAxis` / `SetFromAngleAxis`; never assemble raw `e0..e3` literals.

## Allowed API (concise)

- Classes: `ChQuaterniond`, `ChVector3d`, `ChFramed`.
- Create: `QuatFromAngleAxis`, `QuatFromAngleX/Y/Z`, `SetFromAngleAxis`, `QUNIT`.
- Read: `body.GetRot()`, `q.e0..e3`, `rot.GetCardanAnglesXYZ()`.
- Apply: `body.SetRot(q)`, `rot.Rotate(v)`, `rot.RotateBack(v)`,
  `joint.Initialize(b1, b2, frame)`.
- Constants: `QUNIT`, `Q_ROTATE_Y_TO_Z`, `Q_ROTATE_Y_TO_X`, `Q_ROTATE_Z_TO_X`,
  `VECT_Z`, `CH_PI`, `CH_PI_2`.

Full authoritative list: `skills/feature/rotations/reference/api.md`.

## Reference

- `skills/feature/rotations/reference/patterns.md` — component access,
  Euler/Cardan conversion, frame transforms (`Rotate`/`RotateBack`), vector
  operations, and worked placement patterns (set orientation, normalize check,
  rotated joint frame).
- `skills/feature/rotations/reference/api.md` — full allowed
  classes/methods/constants contract.

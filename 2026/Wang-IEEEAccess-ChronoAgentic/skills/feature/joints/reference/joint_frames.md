# Reference: Joint Frame Semantics and Hinge-Axis Mapping

Part of the joints skill — read when you must orient a revolute hinge axis or a prismatic guide axis, work out the joint `ChFramed` quaternion, or use body-local attachment frames. The #1 mistake (hinge-axis misalignment) lives here in full; the SKILL.md core carries the one-line rule.

For quaternion and rotation construction details, see `skills/feature/rotations/SKILL.md`.

## Revolute and prismatic frames are NOT interchangeable

Do not reuse a frame rotation from one joint type just because the point is the same.

- Revolute frame rotation defines the hinge axis
- Prismatic frame rotation defines the sliding axis

If you change a joint from prismatic to revolute, recompute the frame orientation from the hinge axis requirement. Do not keep the old guide-axis rotation by default.

## Revolute frame must align to the intended hinge axis

Engine convention: `ChLinkLockRevolute` uses the joint `ChFramed` local +Z as the hinge axis (relative rotation is about that axis). The general rule is independent of gravity or world axes: choose a quaternion `q` for `ChFramed(pivot_pos, q)` such that, in world coordinates, local +Z after the frame rotation coincides with the physical hinge direction (a unit vector `axis_hat`).

General case (always start here):

1. Define the physical hinge as a unit vector `axis_hat` in the world frame (from the mechanism geometry, not from a copied code snippet).
2. Find a rotation `q_align` that maps joint local +Z onto `axis_hat` (same geometric problem as aligning a prismatic's sliding axis, only the physical meaning differs). Use `chrono.QuatFromAngleAxis` when the axis is a simple rotation from +Z, combine `chrono.Q_ROTATE_*` helpers when they apply, or build a rotation from two vectors / axis-angle as in `skills/feature/rotations/SKILL.md`.
3. `joint.Initialize(body_a, body_b, chrono.ChFramed(pivot_pos, q_align))`.

```python
# General pattern: q_align maps local +Z onto the physical hinge direction in world frame
q_align = rotation_z_to_axis_hat  # construct from axis_hat; see skills/feature/rotations/SKILL.md
joint = chrono.ChLinkLockRevolute()
joint.Initialize(body_a, body_b, chrono.ChFramed(pivot_pos, q_align))
sys.AddLink(joint)
```

Coordinate consistency checklist:

1. Fix the motion plane (e.g. XY or XZ) and gravity (e.g. −Y or −Z).
2. For planar swing, the hinge axis must be perpendicular to that plane (in-plane motion iff hinge along the plane normal).
3. Map local +Z to that normal using the general rule above. Do not reuse a prismatic frame or copy `Q_ROTATE_*` without verifying the hinge.

Special cases (reminders):

| Situation | Physical hinge axis (typical) | Frame rotation (typical) |
| --- | --- | --- |
| Identity / default frame | World **+Z** | `chrono.QUNIT` (local +Z = world +Z) |
| Planar **XY** in-world, gravity **−Y**, in-plane motion | World **+Z** (normal to XY) | `chrono.QUNIT` is common in demos |
| Planar **XZ** in-world, gravity **−Z**, in-plane swing | World **±Y** (normal to XZ) | **Not** `QUNIT`; e.g. `QuatFromAngleAxis(chrono.CH_PI_2, chrono.VECT_X)` so local +Z aligns with **Y** |
| Hinge along world **X** or **Y** explicitly | **±X** or **±Y** | `QuatFromAngleAxis` or `Q_ROTATE_*` from `skills/feature/rotations/SKILL.md`—never assume `QUNIT` |
| Tilted or non-cardinal hinge | Arbitrary `axis_hat` | Build `q_align` from `axis_hat` (general case); do not assume `QUNIT` |

Examples (special cases as code):

```python
# Special: planar XY, hinge about world Z (local +Z already world +Z)
joint = chrono.ChLinkLockRevolute()
joint.Initialize(body_a, body_b, chrono.ChFramed(pivot_pos, chrono.QUNIT))
sys.AddLink(joint)
```

```python
# Special: XZ plane swing, gravity along -Z — hinge must be world ±Y, not +Z
q_hinge_y = chrono.QuatFromAngleAxis(chrono.CH_PI_2, chrono.VECT_X)
joint = chrono.ChLinkLockRevolute()
joint.Initialize(body_a, body_b, chrono.ChFramed(pivot_pos, q_hinge_y))
sys.AddLink(joint)
```

Do **not** default to `chrono.QUNIT` for an XZ pendulum with gravity along −Z: the torque from gravity in the swing plane will not match a hinge about +Z.

```python
# WRONG: copied from a prismatic guide example without checking hinge axis
joint = chrono.ChLinkLockRevolute()
joint.Initialize(body_a, body_b, chrono.ChFramed(pivot_pos, chrono.Q_ROTATE_Z_TO_X))
sys.AddLink(joint)
```

## Prismatic frame must map frame +Z onto the guide axis

`ChLinkLockPrismatic` uses the frame's local +Z as the sliding axis. Therefore:

- first identify the desired guide axis
- then rotate the frame so local +Z aligns with that guide axis

`chrono.Q_ROTATE_Z_TO_X` is only the common X-guide example, not a universal default.

```python
# Example: guide along global X
joint = chrono.ChLinkLockPrismatic()
joint.Initialize(slider, ground, chrono.ChFramed(pos, chrono.Q_ROTATE_Z_TO_X))
sys.AddLink(joint)
```

```python
# Example: guide along arbitrary axis_hat
joint = chrono.ChLinkLockPrismatic()
joint.Initialize(slider, ground, chrono.ChFramed(pos, rotation_z_to_axis_hat))
sys.AddLink(joint)
```

## Use body-local frames when the attachment point belongs to each body

For linkages such as crank-rod or rod-slider, the body-local
`Initialize(body_a, body_b, True, frame_a, frame_b)` form is preferred because
each marker is defined in the body it belongs to.

Frame semantics (the load-bearing detail): with the `True` flag,
`frame_a` is expressed in `body_a`'s local frame and `frame_b` in
`body_b`'s local frame. Each frame names the point ON THAT BODY where the
joint attaches. At `Initialize` time both bodies must already be posed so that
`frame_a` and `frame_b` map to the SAME world point (see the geometry-consistency
pitfall in SKILL.md), otherwise the solver imposes an impossible
constraint and the sim diverges.

```python
joint = chrono.ChLinkLockRevolute()
joint.Initialize(body_a, body_b, True, frame_a_local_to_body_a, frame_b_local_to_body_b)
sys.AddLink(joint)
```

Double-pendulum example: the second arm's near end hinges to the first arm's
far end. Each arm is a length-`L` rod modeled with its origin at its own center,
so the near end is at local `-L/2` and the far end at local `+L/2` along the arm
axis (here +X):

```python
# arm1 origin at its center; arm2 origin at its center.
hinge2 = chrono.ChLinkLockRevolute()
hinge2.Initialize(
    arm1, arm2, True,
    chrono.ChFramed(chrono.ChVector3d(+L / 2, 0, 0), chrono.QUNIT),  # arm1 FAR end (local +X)
    chrono.ChFramed(chrono.ChVector3d(-L / 2, 0, 0), chrono.QUNIT),  # arm2 NEAR end (local -X)
)
sys.AddLink(hinge2)
```

Pose `arm2` so its local `-L/2` lands on `arm1`'s local `+L/2` in world space
before initializing. (The hinge-axis quaternion still follows the revolute
hinge-axis rule above; `QUNIT` here only if the physical hinge is the local +Z
of both frames.)

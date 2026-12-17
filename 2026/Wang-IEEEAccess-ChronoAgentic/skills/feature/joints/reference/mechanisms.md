# Reference: Mechanism Connectivity and Slider-Crank

Part of the joints skill — read when assembling a multi-body linkage (slider-crank, fixed-guide rod-slider, double pendulum) and you need the canonical connectivity tables and per-joint topology rules.

## Fixed guide means prismatic to GROUND

If a body slides along a fixed rail, the prismatic belongs between the slider and ground, not between the slider and another moving body.

```python
guide_axis = chrono.ChVector3d(1, 0, 0)  # example only
guide_pos = chrono.ChVector3d(guide_x, guide_y, guide_z)

frame_prismatic = chrono.ChFramed()
frame_prismatic.SetPos(guide_pos)
frame_prismatic.SetRot(guide_rotation_that_maps_frame_Z_to_guide_axis)

joint_slider_ground = chrono.ChLinkLockPrismatic()
joint_slider_ground.Initialize(slider, ground, frame_prismatic)
sys.AddLink(joint_slider_ground)
```

## Fixed-guide rod-slider linkage uses revolute at rod-slider

When a connecting rod attaches to a slider that already moves on a fixed guide:

- Rod-Slider = Revolute
- Slider-Ground = Prismatic

Do not replace the rod-slider pin with a prismatic. That changes the mechanism.

## Team convention for revolute links

Use `chrono.ChLinkLockRevolute()` as the default revolute implementation for these MBS skills and demos.

```python
# CORRECT
joint = chrono.ChLinkLockRevolute()
```

```python
# WRONG for this skill family
joint = chrono.ChLinkRevolute()
```

## Canonical connectivity: slider-crank

Slider-crank (ground-truth topology). Each joint connects two DISTINCT bodies;
the floor/truss is the fixed body (`SetFixed(True)`):

| Connection | Link | Note |
|---|---|---|
| crank ↔ floor | `ChLinkMotorRotationSpeed` | full motor-link, NO separate revolute |
| crank ↔ rod | `ChLinkLockRevolute` | crank-pin |
| rod ↔ piston | `ChLinkLockRevolute` | wrist-pin |
| piston ↔ floor | `ChLinkLockPrismatic` | slides on the fixed guide |

If the crank is driven by a torque motor instead, add a crank↔floor
`ChLinkLockRevolute` as well (per the motor-type rule in SKILL.md core).

For the gear-train connectivity and epicyclic composition, see `reference/gears.md`.

## Planar joint

Planar joint: the in-plane (point-on-plane) constraint is `ChLinkLockPlanar`;
there is no `ChLinkLockPointPlane`.

## Connectivity verification rule

Before finalizing any mechanism, confirm:

- every joint connects two DISTINCT bodies (never a body to itself);
- the fixed reference (floor / truss / ground) has `SetFixed(True)`;
- a `ChLinkMotorRotationSpeed`/`Angle` is NOT paired with a redundant revolute at
  the same pivot (it is already a full motor-link);
- a fixed-guide slider has its prismatic between slider and ground, and the
  rod-slider pin is a revolute.

## Lock Joint (`ChLinkLockLock`) for Fixed Connections

Use `ChLinkLockLock` when two bodies must move together as a single unit (they share the same position and rotation). Common use: structural axle or connector that visually links two bodies but has no independent motion.

3-arg form:
```python
joint = chrono.ChLinkLockLock()
joint.Initialize(body1, body2, chrono.ChFramed(connection_point, q_alignment))
sys.AddLink(joint)
```
The `connection_point` is interpreted as a body-local coordinate on `body1`.

Pattern, axle connecting two bodies:
```python
# body_a: one end of axle (e.g., at pivot)
# body_b: other end (e.g., disc at far end of axle)
# axle_pos: midpoint between body_a and body_b attachment points

axle.SetPos(axle_pos)

# Lock joint at body-local origin on axle, connecting to body_b
axle_to_bodyb = chrono.ChLinkLockLock()
axle_to_bodyb.Initialize(axle, body_b, chrono.ChFramed(chrono.ChVector3d(0, 0, 0), chrono.QUNIT))
sys.AddLink(axle_to_bodyb)
```

Rule: When using `ChLinkLockLock`, both bodies must be created and positioned first. The joint enforces that `body1.frame_origin = body2.frame_origin` in world coordinates. If the declared frame positions don't match the actual body positions, the constraint will be impossible and the simulation will diverge.

## Spherical Joint Initialization: 3-arg vs 5-arg

`ChLinkLockSpherical` has two main initialization forms:

3-arg form (used in demos):
```python
joint = chrono.ChLinkLockSpherical()
joint.Initialize(body1, body2, chrono.ChFramed(connection_point))
# connection_point is in body1's body-local coordinates
# The frame on body2 is automatically aligned to the same world point
```

5-arg form (explicit relative frames):
```python
joint.Initialize(body1, body2, True,  # rel_frames=True
                chrono.ChFramed(local_point_on_body1),   # point in body1's local frame
                chrono.ChFramed(local_point_on_body2))   # point in body2's local frame
# Explicitly specifies where on each body the joint connects
```

Use 5-arg when: the connection points matter for geometry (e.g., anchor points not at body center).

Common mistake: using world-space coordinates instead of body-local coordinates in the frame, causing the joint to connect at wrong positions.

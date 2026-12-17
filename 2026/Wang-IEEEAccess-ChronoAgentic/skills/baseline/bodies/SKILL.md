---
name: bodies
description: >
  Baseline rigid-body creation — mass, geometry, collision shapes, visual assets.
  Read when populating a scene with floors, objects, cranks, pistons, pendulum arms, or any
  physical part. Triggers: ChBodyEasyBox/Sphere/Cylinder factories, FULL-extents (not half)
  box sizing, easy-vs-manual body choice, and cylinder-axis orientation (which body-local axis
  the cylinder points along, whether the visual is auto-added).
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: mbs
  tier: baseline
  set: skills
---

# Skill: MBS Body Creation

## Which constructor

- Floors, walls, crates, balls: `ChBodyEasyBox(x, y, z, density, visual, collide, material)`,
  `ChBodyEasySphere(radius, density, visual, collide, material)`. They add their own
  visual shape; do not add it again.
- A post or column along a world axis: `ChBodyEasyCylinder(chrono.ChAxis_Z, radius,
  height, density, visual, collide, material)`. The axis argument is the cylinder's
  axis in the body frame.
- A link that turns or is oriented freely (crank, rod, pendulum arm), a body with a
  given mass rather than density, or an object made of several shapes: a manual
  `ChBody` with `AddVisualShape` and `AddCollisionShape`. A `ChVisualShapeCylinder`
  lies along body Z (`reference/manual_bodies_rotation.md` has the orientation recipe).
- `SetFixed(True)` for anything that must not move.

## Boxes take full extents

Every box constructor (`ChBodyEasyBox`, `ChVisualShapeBox`, `ChCollisionShapeBox`,
scalar or `ChVector3d` form) takes the full size along each axis, never half. Half
sizes give a body half as large on every axis, which then seems to float away from
whatever it should touch.

## A manual `ChBody`

- The centre of mass is the body origin, and `SetInertiaXX` is about that point. An
  origin at a construction point (the foot of a ladder, the base of a pin) puts all
  the mass there, and the body then rotates about its contact as if weightless. Put
  the origin at the centre of mass and offset every shape by it, or use
  `ChBodyAuxRef` with `SetFrameCOMToRef`.
- `body.EnableCollision(True)` is required after `AddCollisionShape`; otherwise the
  body falls through the floor.
- Derive the inertia from the mass and the shape. Chrono does not check it: for
  rotation about an axis `I <= m * r_max**2`, and a solid cylinder has `I = m * r**2 / 2`.

## Every body exists before the first step

A body added inside the loop does not collide (the collision system was built at the
first step; `system.GetCollisionSystem().BindItem(body)` repairs that) and never
renders (the sensor scene is compiled once, with no repair). So nothing is spawned,
split or emitted by adding bodies.

- Build everything first. A body that joins the action later waits in a plausible
  place (a rack, a stack, a hand) held by a `ChLinkMateFix`, and is released with
  `system.RemoveLink(latch)` at its time. `SetBroken` and `SetDisabled` do not
  release it.
- Only a non-colliding display body may be moved with `SetPos` inside the loop, and
  only to mirror solved state.

## Surfaces and contact

- A tiled floor or a row of panels is one collision body with the pattern as visual
  shapes. A row of butted collision boxes kicks a rolling body at every seam.
- A body at rest sits a contact offset above its ideal height (a sphere's centre at
  `radius + 6e-10`). Test "on the ground" with a tolerance (`z <= radius + 1e-3`),
  never an equality.

## Forces applied each step

`acc = body.AddAccumulator()` once; each step `body.EmptyAccumulator(acc)`, then
`body.AccumulateForce(acc, force, point, False)` or `body.AccumulateTorque(acc, torque,
False)`. An index that `AddAccumulator` did not return crashes the process.

## Reference

- `reference/api.md`: allowed classes and methods, with examples.
- `reference/manual_bodies_rotation.md`: manual bodies, inertia formulas, orienting a
  cylinder, rotation helpers.
- `reference/assembly_texture.md`: axles, pins and posts, positioning parts that share
  a joint, textures.
- `reference/special_cases.md`: torque-free and high-speed rotation, an inclined box
  ramp, bodies as small as the collision envelope or one step of travel.

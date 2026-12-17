---
name: joints
description: >-
  Connect MBS bodies with kinematic joints, motors, springs, and constraints — revolute, prismatic, spherical, lock, motors, ChLinkTSDA — plus gear and epicyclic/planetary trains. Read when two bodies move relatively in a constrained way, a body rotates about a pivot or slides on a guide, a linkage mixes pivots/guides/motors/springs, or gears/pulleys mesh. Triggers: joint, hinge, pivot, revolute, prismatic, slider-crank, motor, spring, gear, gear train, planetary, epicyclic, pulley, linkage.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: mbs
  tier: feature
  set: skills
---

# Skill: Joints, Motors, Springs, Gears (MBS)

Connect bodies with kinematic constraints, motors, and springs without mixing up
topology or frame semantics. The core rule: identify the physical degree-of-freedom
axis first, then choose joint type and frame orientation so the joint axis matches
that physical intent.

For quaternion/rotation construction see [skills/feature/rotations/SKILL.md](../rotations/SKILL.md);
for planar XY body-orientation see [skills/baseline/bodies/SKILL.md](../../baseline/bodies/SKILL.md); for code
style see [skills/baseline/code_style/SKILL.md](../../baseline/code_style/SKILL.md).

## Fast path

1. For each connection answer: rotation, translation, or neither? About/along which
   axis? Attached to ground or a moving body? Then pick the joint from the DOF, not
   from a copied snippet.
2. Revolute = one rotation about a hinge axis. Prismatic = one translation along a
   guide axis. Motor = actuation, see the motor rule below.
3. Use `chrono.ChLinkLockRevolute()` (NOT `ChLinkRevolute`) as the team default.
4. Align the joint frame's local +Z to the physical axis (hinge or guide) — see the
   hinge-axis rule below, the #1 mistake.
5. Pure jointed MBS with no contact: do NOT call `sys.SetCollisionSystemType()`.
6. Gears/pulleys/planetary: read [reference/gears.md](reference/gears.md) and use the gear summary below.
7. Canonical per-demo defaults (slider_crank/pendulum/mass_spring_damper): see reference/canonical.md (gear: reference/gears.md).

## Core rules

- When a delta REPLACES a joint's type, rename the variable to describe the new joint
  (e.g. prismatic→planar becomes `plane_plane`, not the old `mjointC`) — the truth renames.

### DOF → joint type, and the FULL-motor-link rule

- `ChLinkMotorRotationSpeed` and `ChLinkMotorRotationAngle` are full motor-links:
  they supply the revolute constraint. Adding a separate revolute at that pivot
  double-constrains it.
- `ChLinkMotorRotationTorque` supplies torque only and needs a companion revolute
  when the body otherwise lacks its hinge.
- For exact constructors, `GetVal` overrides, driven-base shutoff and striking
  clearance gates, read [motor recipes](reference/motors.md). Motors require the
  prompt's explicit actuator request and act through the physical link.

### Revolute hinge-axis alignment (the #1 mistake)

`ChLinkLockRevolute` uses the joint `ChFramed` local +Z as the hinge axis. Choose the
quaternion `q` in `ChFramed(pivot_pos, q)` so that local +Z maps onto the physical hinge
direction `axis_hat` in world coordinates. `chrono.QUNIT` is correct ONLY when the hinge
is world +Z (e.g. planar XY). For an XZ-plane swing under −Z gravity the hinge is world
±Y, NOT +Z — do not default to `QUNIT`. Never copy a prismatic's `Q_ROTATE_Z_TO_X` into a
revolute without re-deriving the hinge axis. Prismatic frames likewise map local +Z onto
the guide axis. Full general procedure, the special-case table, and body-local
attachment-frame semantics are in **[reference/joint_frames.md](reference/joint_frames.md)**.

### Pure MBS: omit collision system

If the mechanism has no contact and is fully described by joints, springs, and motors,
do not call `sys.SetCollisionSystemType()`.

### Gear / epicyclic summary (full procedure in [reference/gears.md](reference/gears.md))

- One `ChLinkLockGear` per meshing pair (call `SetTransmissionRatio` + `SetEnforcePhase`).
- Epicyclic = carrier + planet-on-carrier (planet revolute attaches to the CARRIER, the
  carrier revolutes to the truss) + an EXTERNAL sun-planet mesh (`SetEnforcePhase(True)`)
  + an INTERNAL ring mesh (`SetEpicyclic(True)`). The ring may BE the truss.
- Gear-body posture: lay the disc so its axis is world Z with
  `g.SetRot(chrono.QuatFromAngleX(m.pi/2))`, paired with shaft frames
  `QuatFromAngleX(-m.pi/2)`; omitting it renders the set rotated 90 deg from truth.
- Two stability rules (skip → NaN): the ring must be CONCENTRIC with the sun axis; and a
  gear/pulley whose spin axis is off-Z needs its revolute hinge about THAT SAME axis (not
  a `QUNIT`/Z hinge).
- Set the projected integrator once after building:
  `sys.SetTimestepperType(chrono.ChTimestepper.Type_EULER_IMPLICIT_PROJECTED)`.
- Pulley / synchro-belt: `ChLinkLockPulley` (same shaft-frame + `SetEnforcePhase`
  pattern) plus `ChVisualShapeLine` belt segments on the truss.

## Allowed API (concise)

Joints/motors: `ChLinkLockRevolute`, `ChLinkLockPrismatic`, `ChLinkLockLock`,
`ChLinkLockSpherical`, `ChLinkLockGear`, `ChLinkLockPulley`, `ChLinkLockPlanar`,
`ChLinkMotorRotationSpeed/Angle/Torque`. Springs: `ChLinkTSDA`. Functions:
`ChFunction` (override `GetVal`), `ChFunctionConst`, `ChFunctionSine`. Frames/math:
`ChFramed`, `ChVector3d`, `QuatFromAngleAxis`, `QuatFromAngleX/Y`, `QUNIT`,
`Q_ROTATE_Z_TO_X`, `VECT_X`, `CH_PI`, `CH_PI_2`, `VNULL`. Viz: `ChVisualShapeSpring`,
`ChVisualShapeCylinder`, `ChVisualShapeLine`, `ChLineSegment`, `ChColor`. Add links
with `sys.AddLink(...)`. Full signatures, the spherical 3-arg/5-arg forms, and the
PSOR solver-tuning constants are in **[reference/api.md](reference/api.md)**.

## Pitfalls to Avoid

- Torque motor without a companion revolute at a ground pivot (hinge missing). Note:
  `ChLinkMotorRotationSpeed`/`Angle` are full motor-links — adding a revolute
  double-constrains.
- Rod-slider prismatic in a fixed-guide linkage; or a missing slider-ground prismatic.
- Using `ChLinkRevolute` instead of the team's `ChLinkLockRevolute` convention.
- Copying `Q_ROTATE_Z_TO_X` from a prismatic example into a revolute without checking
  the hinge axis; treating it as the only valid prismatic rotation.
- Defaulting `QUNIT` for a revolute that swings in XZ under −Z gravity (hinge should be
  ±Y), or using `QUNIT` without first defining `axis_hat` and aligning local +Z to it.
- Using `ChLinkLockPointPlane` for a planar constraint; the correct class is
  `ChLinkLockPlanar`.
- Passing mass to `ChBodyEasySphere` instead of density; using `(1,1,1)` for sphere
  inertia instead of `(2/5)*m*r²`.
- Geometry inconsistency: before creating a joint, verify body positions and declared
  joint frame positions are consistent. If body A is at `P_A` and body B at `P_B`, a
  joint with frame `F_A` (A-local) and `F_B` (B-local) requires
  `P_A + Rotate(F_A) == P_B + Rotate(F_B)` in world space. A mismatch makes the solver
  impose impossible constraints → explosion or divergence.
- Body-local connection points must lie on or within the body's geometry, not at an
  arbitrary distance that places the joint outside the structure.

### State and load evidence

Hold `wr = link.GetReaction1()` / `GetReaction2()` before reading `.force` or
`.torque`: chaining returns dangling SWIG member references. In the opposite
case, `GetPos`/`GetRot`/velocity getters are live references; copy vectors or
quaternions before stepping when computing before/after deltas.

Score actuator loads from the physical load path; `GetMotorForce()` is a diagnostic
constraint multiplier and must not score the physics. For rectifying constitutive
laws, score the closed-form state-based energy and report path integrals separately.
Details and measured counterexamples: [reactions and energy](reference/reaction_and_energy.md).

## Read only the relevant details

| Trigger | Reference |
|---|---|
| Connection topology / fixed guides / slider-crank / spherical or planar joints | [Mechanisms](reference/mechanisms.md) |
| Hinge/guide axes or body-local attachment frames | [Joint frames](reference/joint_frames.md) |
| Rotational motor / striking limb / driven base | [Motors](reference/motors.md): full-link rules, profile API, swept clearance, continuous shutoff and grounded load paths |
| Nonlinear RSDA/TSDA or mirrored limbs | [Spring laws](reference/spring_laws.md): director lifetimes, rest-before-offset initialization, body-order and mirrored signs |
| Initial assembly offset / added mass / travel limits / arches / heavy-light load chains | [Constraint stability](reference/constraint_stability.md): two-sided violations, unilateral conditioning, cylindrical supports and complete force census |
| Reaction, before/after state, energy or actuator-force witnesses | [Reactions and energy](reference/reaction_and_energy.md) |
| Breakable rigid-shell welds | [Fracture](reference/fracture.md): seam frames, both section moduli and sustained release criterion |
| Gears / planetary sets / pulleys | [Gears](reference/gears.md): topology, shaft posture and projected integrator |
| Linear spring / link or spring visuals / stiff spring-chain tuning | [Spring and link visuals](reference/links_springs_viz.md) |
| Exact API signature | [API contract](reference/api.md) |
| Reproducing slider-crank, pendulum, mass-spring-damper or gear demo | [Canonical anchors](reference/canonical.md) |

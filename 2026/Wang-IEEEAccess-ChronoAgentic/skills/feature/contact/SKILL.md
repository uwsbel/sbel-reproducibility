---
name: contact
description: Enable contact detection and collision response between bodies using the correct contact material. Read for contact, collision, friction, restitution, NSC/SMC materials, or collision-shape construction.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: mbs
  tier: feature
  set: skills
---

# Skill: Contact / Collision

```python
system.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
material = chrono.ChContactMaterialNSC()
material.SetFriction(0.5)
material.SetRestitution(0.1)
floor = chrono.ChBodyEasyBox(4, 4, 0.1, 1000, True, True, material)   # visualize, collide
floor.SetFixed(True)
system.Add(floor)
```

## Rules

- The material class matches the system: `ChContactMaterialNSC` with `ChSystemNSC`
  (rigid impacts, rolling, stacking, granular beds), `ChContactMaterialSMC` with
  `ChSystemSMC` (compliant contact, continuous contact forces). Momentum passed along
  a touching chain (Newton's cradle) needs Hertzian SMC. In SMC, `SetRestitution` tunes
  damping, not an impact velocity ratio ([SMC](reference/smc.md)).
- Every colliding body gets the material, through its `ChBodyEasy*` constructor or its
  `ChCollisionShape*`. A manual `ChBody` also needs `EnableCollision(True)`.
- **An NSC material with restitution needs an explicit `SetMinBounceSpeed`.** With
  restitution above zero and rolling or spinning friction, a body that has slowed to
  rest sinks steadily into its support unless the system's minimum bounce speed was
  set. Measured on PyChrono 10 (15 mm sphere on a fixed box, restitution 0.1, rolling
  friction 0.002 m, step 1e-3 s): it sank 6.5 mm in 2 s. Calling
  `system.SetMinBounceSpeed(v)` with any `v` from 0.001 to 0.5 m/s, or setting
  restitution to 0, removed the sinking completely. Changing the collision envelope,
  the solver type or iterations, or `SetMaxPenetrationRecoverySpeed` did not; a
  smaller time step only reduced it.

  ```python
  system = chrono.ChSystemNSC()
  system.SetMinBounceSpeed(0.05)   # impacts slower than this are inelastic
  ```

- **Scale the collision envelope and margin to the scene.** `ChSystemNSC()` sets the
  defaults to envelope 0.03 m and margin 0.01 m, sized for vehicles and terrain. In a
  scene of small objects the envelope invents contacts across intended gaps, and a
  shape thinner than the margin explodes. Set both after constructing the system and
  before the first body:

  ```python
  chrono.ChCollisionModel.SetDefaultSuggestedEnvelope(0.002)  # well under the smallest gap
  chrono.ChCollisionModel.SetDefaultSuggestedMargin(0.001)    # under the thinnest shape
  ```

  Thin shapes, compound proxies and curved contact paths: [geometry](reference/geometry.md).
- A round body that must slow down and stop needs rolling and spinning friction, which
  are lengths in metres, not sliding friction alone ([rolling](reference/rolling.md)).
- A running surface is one collision body. A row of butted collision boxes kicks a
  rolling body at every seam; draw the pattern with visual shapes.
- NSC delivers only part of the restitution set on the material: measure the bounce
  rather than trusting the setter ([impacts](reference/impacts.md)).
- `ReportAllContacts` reports no contacts on alternate steps when rolling or spinning
  friction is non-zero; count with `GetNumContacts()` instead ([audits](reference/audits.md)).

## References

| When | Read |
| --- | --- |
| Other material or shape constructors, manual bodies | [Construction](reference/construction.md) |
| Any SMC scene, extreme mass ratios, FEA or terrain contact | [SMC](reference/smc.md) |
| Small or thin shapes, curved load paths, tiled roads | [Geometry](reference/geometry.md) |
| Rolling and stopping bodies, wheels on rails, slip | [Rolling](reference/rolling.md) |
| Release from rest, bounce, restitution | [Impacts](reference/impacts.md) |
| A force applied in steps, tipping, pushing, a linked pair that also touches | [Pushing](reference/pushing.md) |
| Granular flow, a settled bed, a shell that breaks apart | [Granular](reference/granular.md) |
| Counting contacts, reading contact forces | [Audits](reference/audits.md) |
| Allowed classes and methods | [API contract](reference/api.md) |

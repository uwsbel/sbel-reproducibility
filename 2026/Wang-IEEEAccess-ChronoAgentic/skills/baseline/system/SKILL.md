---
name: system
description: >
  Create and configure the PyChrono ChSystem at the top of EVERY script — pick the
  contact method (NSC vs SMC), set gravity, enable the collision system, set the data
  path, and honor the scene up-axis. Read first; owns the world conventions every other
  baseline/feature skill depends on. Triggers: ChSystem, ChSystemNSC, ChSystemSMC,
  NSC vs SMC, gravity, SetGravityY, collision system, SetCollisionSystemType, BULLET,
  data path, SetChronoDataPath, up-axis, Y-up, Z-up, solver, PSOR.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: mbs
  tier: baseline
  set: skills
---

# Skill: MBS System Creation

Create the `ChSystem` first, before any body or link.

```python
system = chrono.ChSystemNSC()
system.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)   # whenever anything can touch
system.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, -9.81))   # along the spec's up axis
system.SetSolverType(chrono.ChSolver.Type_PSOR)
system.GetSolver().AsIterative().SetMaxIterations(150)
```

## Contact method

- `ChSystemNSC`: rigid, impulsive contact. The default for rigid bodies: rolling,
  sliding, stacking, impacts, linkages, most robots.
- `ChSystemSMC`: penalty contact. Use it for granular media, soft or compliant
  materials, deformable terrain, FEA, or when a continuous contact force is needed.
- The contact material class must match the system: `ChContactMaterialNSC` with NSC,
  `ChContactMaterialSMC` with SMC.
- A wrapper vehicle (`HMMWV_Full` and the like) owns its system: do not create one,
  and set the collision type on `vehicle.GetSystem()` after `Initialize()`
  (`reference/wrapper_vehicles.md`).

## Collision system

`SetCollisionSystemType(Type_BULLET)` right after creating the system, in every scene
where bodies can touch. Without it nothing collides. Leave it out only for a purely
jointed mechanism with no contact.

## Gravity

- `SetGravitationalAcceleration(ChVector3d)` sets the exact vector; a zero vector turns
  gravity off.
- `SetGravityX()`, `SetGravityY()`, `SetGravityZ()` take no arguments and point along
  the negative axis with magnitude 9.8, not 9.81.

## Data path

`chrono.GetChronoDataPath()` already points at the bundled data; build asset paths
from it or with `chrono.GetChronoDataFile(relative)`. Never write an absolute machine
path. Call `SetChronoDataPath` only for a custom asset root, with a trailing `/`
(`reference/data_path.md`).

## Calls that do not exist

| Wrong | Right |
|---|---|
| `system.SetGravityZ(-9.81)` | `system.SetGravityZ()` |
| `system.Set_G_acc(vec)` | `system.SetGravitationalAcceleration(vec)` |
| `system.SetMaxIterations(n)` | `system.GetSolver().AsIterative().SetMaxIterations(n)` |

## Solver convergence

- 150 iterations is thin for a scene with about a thousand contacts plus joints and
  motors. An under-converged solve shows as bodies sinking into each other, sudden
  impulses, or a steady tilt that looks like real physics. Before blaming mass or
  geometry, read `system.GetSolver().AsIterative().GetError()` each step and raise the
  iteration count until the worst value is below 1. PSOR error falls roughly as 1/n.
- An error that stays high after more iterations is conditioning: reduce the time
  step.
- Do not change the solver type as a fix. Barzilai-Borwein at the same iteration count
  failed to converge a model that PSOR handled.

## Energy drift without contact

`EULER_IMPLICIT_LINEARIZED`, the default time stepper, does not conserve energy. On a
system with no dissipation that runs long (an orbit, a free pendulum, an oscillator)
energy drifts steadily in one direction, in proportion to the time step, with no other
symptom. If the force law is exact and a conserved quantity still walks one way, it is
integration error: reduce the time step, sizing it from the drift measured over the
full duration, not a shortened run. Change the stepper only as a separate step.

## Reference

- `reference/api.md`: allowed classes and methods, solver tuning.
- `reference/data_path.md`: bundled and custom asset roots.
- `reference/wrapper_vehicles.md`: wrapper-managed vehicles and their construction order.
- `reference/runtime_lookup.md`: looking up the installed API.

---
name: sim-loop
description: >-
  Advance the simulation with the headless time-bounded stepping loop. Use after the system, bodies, joints, and sensor manager are set up — and when to deviate from the plain inline loop. Triggers: time-stepping loop, time_end, DoStepDynamics, manager.Update cadence, reading body/motor/spring state for a physics log.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: mbs
  tier: baseline
  set: skills
---

# Skill: MBS Simulation Loop

```python
while system.GetChTime() < duration - 1e-9:
    manager.Update()                  # all sensors, once per physics step
    system.DoStepDynamics(time_step)  # exactly one step per pass
```

- The loop is bounded by simulated time. There is no frame counter, render batch or
  window in it; the camera samples at its own rate.
- The step is an argument of `DoStepDynamics`, not a setting of the system. Typical
  values: 1e-3 s for mechanisms and most rigid scenes, up to 5e-3 s for slow ones,
  1e-4 s for SMC soft contact, 1e-3 to 1e-2 s for FEA.
- A vehicle replaces the bare step with its Synchronize/Advance sequence
  (`skills/baseline/render/reference/loop_variants.md`). A ROS scene adds
  `ros_manager.Update(time, time_step)` and stops when it returns `False`
  (`skills/feature/ros/SKILL.md`).
- `GetPos()`, `GetPosDt()` and `GetAngVelLocal()` return a live reference into the
  body. A handle taken before a step shows the value after it, so a before/after
  difference comes out as zero. Copy first: `p0 = chrono.ChVector3d(body.GetPos())`,
  or keep the scalar (`z0 = body.GetPos().z`).
- Write the numbers the request asks about to a CSV under `data/` inside the loop, and
  read each value in the same pass that stepped.

`reference/state_getters.md`: solver and time-stepper settings, stopping at a time,
setting initial body state, and reading body, motor and spring state.

Part of the render skill — read when your scene is a `veh.*` wrapper vehicle or otherwise needs a loop body other than the plain `manager.Update()` + `sys.DoStepDynamics()` form.

[Render](../SKILL.md) owns the headless policy and plain MBS loop. `time_step`
and `time_end` are the approved plan values, and the stop condition remains part
of the deliverable. Only the physics owner's per-step body differs below.

### Vehicle / terrain scenes: Synchronize/Advance instead of `DoStepDynamics`

For `veh.*` wrapper scenes, the wrapper's `Advance()` internally steps the
wrapper-owned `ChSystem`, so do NOT also call `sys.DoStepDynamics()` (that
double-steps with stale driver inputs). Only the per-step body changes:

```python
while hmmwv.GetSystem().GetChTime() < time_end:
    sim_time = hmmwv.GetSystem().GetChTime()
    driver_inputs = driver.GetInputs()
    driver.Synchronize(sim_time)
    terrain.Synchronize(sim_time)
    hmmwv.Synchronize(sim_time, driver_inputs, terrain)
    driver.Advance(time_step)
    terrain.Advance(time_step)
    hmmwv.Advance(time_step)        # internally calls DoStepDynamics
    manager.Update()                # sensor pump: exactly once per step
```

For a wrapper constructed with an external `ChSystem`, its `Advance()` does not
own integration: call that system's `DoStepDynamics(time_step)` once after the
module Advance calls. The [vehicle owner](../../../feature/vehicle/wheeled_vehicle/SKILL.md)
owns this constructor-dependent distinction. Other solvers/couplers likewise keep
their declared advancement owner; do not infer it from the presence of sensors.

### `manager.Update()` placement

Call `manager.Update()` exactly ONCE per physics step (so the sensor sees every
post-step pose) — never more than once per step, and never only every Nth step
(see [manager](../../../feature/sensor/manager/SKILL.md) and
[camera](../../../feature/sensor/camera/SKILL.md)). The camera saves its own PNG frames via
its `ChFilterSave` filter chain; capture-cadence and multi-camera stutter rules are
in [capture integration](capture_protocol_notes.md).

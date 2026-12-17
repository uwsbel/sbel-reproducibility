# Viper / Curiosity — DC-motor driver + per-step control

Part of the rover skill — read when building a Viper or Curiosity rover and you
need the driver attach + per-step steering loop.

## DC-motor steering driver

Viper and Curiosity share the SAME topology: the rover owns its bodies (you
pass `system` to the constructor), you attach a DC-motor driver via
`SetDriver`, then `Initialize` with a placement frame.

```python
# Viper
rover  = robot.Viper(system)
driver = robot.ViperDCMotorControl()
rover.SetDriver(driver)

# (Curiosity is identical: robot.Curiosity / robot.CuriosityDCMotorControl)

init_pos = chrono.ChVector3d(0, 0.2, 0)
init_rot = chrono.ChQuaterniond(1, 0, 0, 0)            # identity (w,x,y,z)
rover.Initialize(chrono.ChFramed(init_pos, init_rot))  # Initialize takes a ChFramed
```

- `Initialize(ChFramed)` takes a frame (pos + rot), NOT a bare position.
- **`SetDriver(...)` must be called BEFORE `Initialize(...)`.**
- The driver is `ViperDCMotorControl` / `CuriosityDCMotorControl` (verified in
  9.0.0; expected-good on 10.0, not re-verified). Do not pass a custom controller object.

## Per-step control (Viper / Curiosity)

Each step set the steering on the driver, then call `rover.Update()` so the
rover propagates the command into its motors, then `DoStepDynamics`. Steering is
ramped smoothly (sudden jumps destabilize the suspension); the practical max is
about `pi/6` rad.

```python
import math

time_step = 1e-3
max_steering = math.pi / 6
time = 0
while vis.Run():
    time += time_step

    # ramp steering: hold straight, turn in, then back out
    steering = 0.0
    if 2 < time < 7:
        steering = max_steering * (time - 2) / 5      # ramp up
    elif 7 < time < 12:
        steering = max_steering * (12 - time) / 5     # ramp down
    driver.SetSteering(steering)

    rover.Update()        # REQUIRED every step after SetSteering

    vis.BeginScene(); vis.Render(); vis.EndScene()
    system.DoStepDynamics(time_step)
```

To drive straight, just `driver.SetSteering(0.0)` + `rover.Update()` each step.
The DC-motor drive is always on; the driver only controls steering, so the rover
rolls forward by default.

(See `reference/baseline/render` cross-references in the parent skill for the
loop and `baseline/system` for the collision system.)

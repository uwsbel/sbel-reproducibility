---
name: ros
description: ChROS / ROS2 bridge (pychrono.ros) — publish/subscribe sim, sensor, or vehicle state over a ROS2 graph, or register a custom Python ChROSHandler. Read when the plan mentions ChROSPythonManager, rclpy, /tf, /clock, ROS topics, or driving the sim over ROS. The ChROSPythonManager + handlers are SCORED CORE.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: ros
  tier: feature
  set: skills
---

# Skill: ChROS / ROS2 Bridge

Publish (and subscribe to) Chrono simulation state over a ROS2 graph using
`pychrono.ros`. A `ChROSPythonManager` owns handlers, each mapping one Chrono
object (a body, a sensor, a vehicle driver, a TF tree) to a ROS2 topic at its own
publish rate. The manager ticks every physics step and pumps the handlers whose
rate is due. The `ChROSPythonManager` + handlers + `Update` call are the
truth-style data output for a ROS plan, **scored core**, never `# review-only`.

> ROS is an ADD-ON LAYER over a base scene. Read the baseline skills plus the
> by-feature skills the base scene needs FIRST, then add the ROS handlers from
> here. A ROS handler is only as good as the Chrono object behind it: a sensor
> handler needs the sensor + its access filter + a `ChSensorManager`; a vehicle
> handler needs the vehicle wrapper + driver. Build those from their owning skills
> first.
>
> - sensor-publishing scene: baseline + `feature/sensor/manager` +
>   `feature/sensor/camera` (and the relevant lidar/GPS/IMU setup), THEN add the
>   matching `ChROS*Handler`.
> - vehicle-over-ROS scene: baseline + `feature/vehicle/wheeled_vehicle` +
>   `feature/vehicle/terrain` + `feature/vehicle/driver` (+ `feature/sensor/manager`
>   if a sensor is also published), THEN add `ChROSDriverInputsHandler` +
>   `ChROSBodyHandler`.
> - plain-MBS + custom handler: baseline + `baseline/bodies`, THEN a custom
>   `ChROSHandler` subclass + `ChROSBodyHandler` / `ChROSTFHandler`.

## PyChrono 10.0 handler compatibility (verified on the pychrono10 source build, 2026-07-23)

Chrono 10.0 reworked Chrono::ROS into an **IPC/subprocess** design (`chrono_ros_node`
runs the ROS graph in a child process). Verified on this box's source build:

- **`RegisterPythonHandler` NO LONGER EXISTS** (`hasattr(chros.ChROSManager,
  'RegisterPythonHandler') == False`). ALL handlers register via **`RegisterHandler`** —
  both built-ins AND Python subclasses of `chros.ChROSHandler` (SWIG directors are on,
  so subclassing still works; only the registration call changed).
- `ChROSPythonManager()`, `ChROSClockHandler()`, and the built-in body/TF/driver/sensor
  handlers are all present and constructible. Built-in constructors follow the canonical
  demo signatures, e.g. `ChROSBodyHandler(rate, body, "~/topic")`,
  `ChROSDriverInputsHandler(rate, driver, "~/topic")`, `ChROSClockHandler()`,
  `tf = ChROSTFHandler(rate); tf.AddTransform(bodyA, "a", bodyB, "b")`.
- Still good practice to `help(chros.ChROS*Handler)` before relying on a constructor you
  have not run — but the RegisterPythonHandler-vs-RegisterHandler split below is settled.

## Fast path

1. Build the base scene from its owning skills first (sensor / vehicle / MBS).
2. `ros_manager = chros.ChROSPythonManager()` (always the Python manager, NOT
   `ChROSManager`).
3. Register `ChROSClockHandler()` FIRST, then the plan's handlers
   (see `reference/handlers.md` for exact constructors).
4. Call `ros_manager.Initialize()` exactly ONCE, after all registration, before
   the loop.
5. In the loop, call `if not ros_manager.Update(time, time_step): break` once per
   step, AFTER the per-step state updates for the scene type (see Update order).
6. Wrap the script in `def main()` + `if __name__ == "__main__": main()`.

Canonical per-demo defaults (handler/sensros/vehros): see reference/canonical.md.

## Manager Setup (canonical)

Always use `chros.ChROSPythonManager()`, NOT the bare `chros.ChROSManager()`.
The Python manager is required to host Python-subclass (director) handlers; the bare
C++ manager cannot. Every handler — built-in or Python subclass — is added with
`RegisterHandler` (the old `RegisterPythonHandler` was removed in 10.0). Use the Python
manager even in a sensor/vehicle scene that has no custom handler, so the script
stays uniform.

```python
import pychrono.ros as chros

ros_manager = chros.ChROSPythonManager()

# 1. Clock handler FIRST — publishes /clock so the ROS graph is time-synced to sim.
ros_manager.RegisterHandler(chros.ChROSClockHandler())

# 2. ... register all the other handlers (body / TF / sensor / driver / custom) ...

# 3. Initialize ONCE, after ALL registration, before the loop.
ros_manager.Initialize()
```

Loop contract, call `Update` once per physics step and break on failure:

```python
if not ros_manager.Update(time, time_step):
    break
```

`Update(time, time_step)` returns `False` if the ROS layer has shut down (e.g. the
node was killed); the canonical demos break the loop on that. The manager
internally only ticks each handler when its own rate is due, so passing the full
`time_step` every step is correct regardless of per-handler Hz.

## Core rules

- **`ChROSClockHandler()` is registered first** (default topic `/clock`).
- **`Initialize()` exactly once**, after every `RegisterHandler`, before the loop.
  Calling it twice, or before all handlers are registered, drops the un-registered
  handlers.
- **All handlers use `RegisterHandler`** (10.0 IPC design) — built-in `ChROS*Handler`s
  AND Python `ChROSHandler` subclasses alike. `RegisterPythonHandler` was removed; do not
  emit it. Still use `ChROSPythonManager()` (not the bare `ChROSManager()`) so Python
  director subclasses are hosted correctly.
- **`def main()` + guard (scored core):** a ROS script is the ONE case that uses
  `def main()` + an `if __name__ == "__main__": main()` guard (the truth does).
  Every other `skills` script stays flat top-level.
- **ROS2 / rclpy must be sourced** before the script runs; run under
  `scripts/runtime/chrono_env.sh` (it sources the ROS2 overlay). `import rclpy` /
  `import pychrono.ros` fail from the bare chrono env.
- **`ros_manager.Update()` goes AFTER** the state-producing per-step updates
  (sensor pump / vehicle advance / `DoStepDynamics`) so handlers read current
  state.

> **LASER_SCAN vs POINT_CLOUD2 (session-critical build runtime note):** match
> the truth's lidar message type in the committed scored core (the source-only
> judge compares against it). On the 9.0.0 build this was hit on (not re-verified
> on 10.0), a `POINT_CLOUD2` handler can
> segfault on large point clouds (unguarded memmove on a not-ready async buffer);
> `LASER_SCAN` is stable. If the validation run crashes, treat it as an accepted
> record-time limitation, keep the truth's message type in the committed artifact;
> the review video is optional VLM input, not scored. Do **NOT** downgrade the
> committed handler just to make the record run pass. (Same principle as the OptiX
> `ChFilterVisualize`+Irrlicht segfault in `feature/sensor/manager`.)

## Update Order Per Scene Type

The handler reads the Chrono object's state when `ros_manager.Update()` fires, so
that call must come after the per-step updates that produce the state. The
order differs by scene family:

### Sensor scene (sensor manager, no vehicle)

```python
sens_manager.Update()                       # pump sensors -> fills their buffers
if not ros_manager.Update(time, time_step): # publish sensor/body/TF state to ROS
    break
sys.DoStepDynamics(time_step)               # then advance physics
```

### Vehicle scene (wrapper + driver + terrain)

```python
driver_inputs = driver.GetInputs()
driver.Synchronize(time)
terrain.Synchronize(time)
hmmwv.Synchronize(time, driver_inputs, terrain)

sens_manager.Update()        # only if a sensor is also published

driver.Advance(time_step)
terrain.Advance(time_step)
hmmwv.Advance(time_step)     # the wrapper's Advance() steps the shared system

if not ros_manager.Update(time, time_step):   # ROS update LAST
    break
```

Do **NOT** also call `sys.DoStepDynamics`, `hmmwv.Advance()` already steps the system
(double-stepping). `ChROSDriverInputsHandler` **subscribes**; the throttle/steer it
receives is applied through `driver` on the next `driver.GetInputs()`.

### Plain MBS

```python
sys.DoStepDynamics(time_step)
time = sys.GetChTime()
if not ros_manager.Update(time, time_step):
    break
realtime_timer.Spin(time_step)    # ch.ChRealtimeStepTimer(), keeps wall-clock ~ sim time
```

Per-handler Hz is independent of `time_step`; the manager handles the rate gating.

## Component-Completeness Checklist

A ROS handler is incomplete without the Chrono object it wraps. Verify:

- Sensor handler (`Camera/Lidar/GPS/Accelerometer/Gyroscope/Magnetometer`)
  REQUIRES: a `sens.ChSensorManager(sys)`, the sensor added to it, that sensor's
  access filter pushed (`ChFilterRGBA8Access`, `ChFilterDIAccess` +
  `ChFilterXYZIAccess`, `ChFilterGPSAccess`, `ChFilterAccelAccess`,
  `ChFilterGyroAccess`, `ChFilterMagnetAccess`), and `sens_manager.Update()` each
  step. No access filter means the handler publishes nothing.
- `ChROSDriverInputsHandler` / `ChROSBodyHandler(..., wrapper.GetChassisBody())`
  REQUIRE the vehicle wrapper + a `ChDriver` (the driver-inputs handler applies
  the subscribed inputs through the driver).
- `ChROSTFHandler` REQUIRES named bodies on both ends of each `AddTransform`.
- Topics are usually `~/...` (node-namespaced), keep that prefix as the demos do.

Per-demo shapes (truth demos):

- sensros = sensor-manager scene: a moving `ground_body` carries a
  camera + lidar + GPS + accelerometer + gyroscope + magnetometer; each gets a
  `ChROS*Handler`, plus a fused `ChROSIMUHandler`. No vehicle. The body is spun
  with `SetAngVelParent` so the sensors see motion.
- vehros = vehicle + terrain scene: `HMMWV_Full` + `RigidTerrain` + `ChDriver`,
  with `ChROSDriverInputsHandler` (subscribe) + `ChROSBodyHandler` on
  `GetChassisBody()`. Turn 3 adds a lidar + `ChSensorManager` +
  `ChROSLidarHandler` (render: headless sensor cam per `baseline/render`).
- handler = plain MBS scene: a plain floor + box MBS whose point is a custom
  `ChROSHandler` subclass registered via `RegisterHandler`, alongside
  `ChROSBodyHandler` + `ChROSTFHandler`.

> **Custom-handler recipe caveat (unverified on the 10.0 IPC build):** the
> `reference/custom_handler.md` / `reference/api.md` recipe publishes from inside
> `Initialize` via `interface.GetNode().create_publisher(...)`. On this build
> `ChROSInterface::GetNode` is `%ignore`d in SWIG and the ROS graph runs in the
> `chrono_ros_node` subprocess, so that direct-rclpy-publish path is NOT confirmed to
> work — the IPC design expects handlers to hand serialized data to the subprocess
> instead. Built-in handlers + Python `ChROSHandler` subclassing (register with
> `RegisterHandler`) ARE verified. If a plan needs a custom publisher, introspect
> `help(chros.ChROSHandler)` for the serialize/`GetSerializedData` hooks and
> execution-test before committing it as scored core.

## Reference

- `reference/handlers.md`: Handler Registry Table (exact constructors) + fused IMU recipe.
- `reference/custom_handler.md`: custom Python `ChROSHandler` subclass recipe.
- `reference/tf_naming.md`: TF frames + body naming (`base_link` root, named children).
- `reference/api.md`: allowed-class list + required-in-generated-code contract.

## See Also

- `skills/feature/sensor/manager/SKILL.md`, `skills/feature/sensor/camera/SKILL.md`: sensor manager + sensor build
- `skills/feature/vehicle/wheeled_vehicle/SKILL.md`, `skills/feature/vehicle/driver/SKILL.md`, `skills/feature/vehicle/terrain/SKILL.md`: vehicle base
- `skills/baseline/render/SKILL.md`: renderer A/B decision for the optional render loop
- `skills/baseline/bodies/SKILL.md`, `skills/baseline/system/SKILL.md`: bodies / system for plain-MBS
- `skills/baseline/code_style/SKILL.md`: ROS handlers are scored core; review-only/strip rules; ROS uses `def main()` + guard
- `skills/baseline/code_style/reference/codegen_contract.md`: canonical lean codegen contract

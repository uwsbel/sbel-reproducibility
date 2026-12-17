---
name: rover
description: Built-in PyChrono rover/robot models — Viper (6-wheel suspension), Curiosity (rocker-bogie Mars rover), TurtleBot (differential drive) from pychrono.robot. Use when the prompt asks for a Viper/Curiosity/Mars/TurtleBot rover on rigid or SCM terrain, optionally with a chassis camera/lidar. The class owns its bodies; you only set steering or per-wheel speed.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: robot
  tier: feature
  set: skills
---
# Skill: Built-in Rovers (Viper / Curiosity / TurtleBot)

Drive one of PyChrono's three **built-in** fully-modeled mobile robots,
`robot.Viper`, `robot.Curiosity`, and `robot.TurtleBot`, on rigid or
SCM-deformable terrain. These ship in `pychrono.robot`: you do NOT load a URDF,
parse meshes, or write a motor controller. The class builds all its own
bodies/joints/motors when you pass it the system; you only set steering / wheel
speeds each step. These three are the ONLY robots in this set, prefer this skill
over generic body-building. Code style is governed by
`skills/baseline/code_style/SKILL.md`; the codegen contract is
`skills/baseline/code_style/reference/codegen_contract.md`.

## Fast path

```python
import pychrono as chrono
import pychrono.robot as robot
import pychrono.sensor as sens

# --- system (rovers use NSC + Bullet) ---
system = chrono.ChSystemNSC()
system.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
system.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, -9.81))   # Z-down
chrono.ChCollisionModel.SetDefaultSuggestedEnvelope(0.0025)
chrono.ChCollisionModel.SetDefaultSuggestedMargin(0.0025)

# --- rigid ground (fixed box, top surface at z=0 under the spawn) ---
ground_mat = chrono.ChContactMaterialNSC()
ground = chrono.ChBodyEasyBox(20, 20, 1, 1000, True, True, ground_mat)
ground.SetPos(chrono.ChVector3d(0, 0, -1))    # Viper / TurtleBot: top at z=-0.5
ground.SetFixed(True)
ground.GetVisualShape(0).SetTexture(chrono.GetChronoDataFile("textures/concrete.jpg"))
system.Add(ground)

# --- rover: pass system to ctor; SetDriver BEFORE Initialize ---
rover  = robot.Viper(system)
driver = robot.ViperDCMotorControl()
rover.SetDriver(driver)                                # MUST precede Initialize
rover.Initialize(chrono.ChFramed(chrono.ChVector3d(0, 0.2, 0),
                                 chrono.ChQuaterniond(1, 0, 0, 0)))
```

Per step (Viper/Curiosity): `driver.SetSteering(a)` then `rover.Update()` then
`system.DoStepDynamics(time_step)`. Full driver + ramp loop:
`reference/viper_curiosity.md`. TurtleBot uses a different API (pose in ctor, no
driver, `SetMotorSpeed`): `reference/turtlebot.md`.

Canonical per-demo defaults (viper/curiosity/turtlebot): see `reference/canonical.md`.

## Core rules

- **The rover OWNS its bodies**: pass `system` to the constructor; it adds its
  own chassis/wheels/suspension/motors. You never `system.Add(...)` the rover.
  Ground is a separate fixed body you build and `system.Add`.
- **`SetDriver(...)` must be called BEFORE `Initialize(...)`** (Viper/Curiosity).
- **BULLET collision is required for the rover↔ground contact**: call
  `system.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)`. Omitting
  it is the #1 deduction for contact scenes (see `baseline/system`).
- Rovers use **`ChSystemNSC` + `ChContactMaterialNSC`**, never SMC.
- Ground z: Viper / TurtleBot ground z = -1 (1 m box, top at -0.5, robot spawns
  above). Curiosity ground z = -0.5 (Curiosity sits lower; box top at 0.0).
- Chassis body (sensor mount / pose logging): `rover.GetChassis().GetBody()`.
- **Loop is the headless time-bounded form** — `while system.GetChTime() < time_end:`
  with `manager.Update()` once per step then ONE `system.DoStepDynamics(time_step)`
  (`baseline/render` owns the loop; do NOT batch a render cadence, do NOT build a
  window). Frame capture comes from the camera's `ChFilterSave` chain;
  `import pipeline_runtime as rec` / `rec.*` calls are review-only (tag
  `# review-only` or wrap in `# >>> review-only >>> … # <<< review-only <<<`).
  `print()` diagnostics and the physics loop are scored core.

## Render (headless sensor cam)

Per repo policy (`baseline/render`), the rover scene renders through an OptiX
`ChCameraSensor` on a `ChSensorManager` — typically one review camera framing the
route plus an optional chassis-mounted camera on `rover.GetChassis().GetBody()`.
Construction: `skills/feature/sensor/manager/SKILL.md` (manager + lights) and
`skills/feature/sensor/camera/SKILL.md` (camera + `ChFilterSave` chain); rover
mount points: `reference/sensors.md`. The legacy Irrlicht window block (9.0.x
back-catalog / explicit user-window override only) is governed by
`skills/baseline/render/SKILL.md`.

## Allowed API (concise)

- System: `chrono.ChSystemNSC`, `SetCollisionSystemType(Type_BULLET)`,
  `SetGravitationalAcceleration`, `ChCollisionModel.SetDefaultSuggested{Envelope,Margin}`.
- Ground: `chrono.ChBodyEasyBox`, `chrono.ChContactMaterialNSC`, `SetPos`,
  `SetFixed`, `GetVisualShape(0).SetTexture`.
- Viper/Curiosity: `robot.Viper` / `robot.Curiosity`,
  `robot.ViperDCMotorControl` / `robot.CuriosityDCMotorControl`, `SetDriver`,
  `Initialize(ChFramed)`, `Update`, `GetChassis().GetBody()`,
  `driver.SetSteering(angle)`.
- TurtleBot: `robot.TurtleBot(system, init_pos, init_rot)`, `Initialize()`
  (no-arg), `SetMotorSpeed(rad_speed, wheel_id)`.
- Sensors: `sens.ChSensorManager`, `sens.ChCameraSensor`, `sens.ChLidarSensor`,
  `manager.AddSensor`, `manager.Update`.
- SCM: `veh.SCMTerrain`, `SetPlane`, `Initialize`, `SetSoilParameters`.

Full contract (classes / methods / constants / canonical examples):
`reference/api.md`.

## Common Errors

- Using SMC: rovers are tuned for `ChSystemNSC` + `ChContactMaterialNSC`.
  Building an SMC system/material is the wrong path.
- Forgetting `SetCollisionSystemType(Type_BULLET)`: the wheel/terrain contact
  needs the collision system; omitting it is the #1 deduction for contact scenes
  (see `baseline/system`).
- Calling `Initialize(pos)` with a bare `ChVector3d`: Viper/Curiosity
  `Initialize` takes a `ChFramed`. TurtleBot's `Initialize()` takes nothing (pose
  is a constructor arg).
- Omitting `rover.Update()` for Viper/Curiosity: steering set on the driver
  never reaches the motors; the rover ignores `SetSteering`.
- Calling `Update()` on TurtleBot: it has none, drive it with
  `SetMotorSpeed` only.
- Wrong wheel id sign/order on TurtleBot: 0 = LEFT, 1 = RIGHT; speeds are
  rad/s. Swapping them inverts the turn direction.
- Steering jumps: ramp steering toward `±pi/6` instead of stepping it; abrupt
  changes destabilize the suspension.
- Mounting a sensor on the wrong body: use `rover.GetChassis().GetBody()` for
  the camera/lidar attach body.

## Reference

- `reference/viper_curiosity.md` — Viper/Curiosity DC-motor driver attach +
  per-step steering ramp loop.
- `reference/turtlebot.md` — TurtleBot's different API (pose in ctor, no driver,
  no `Update`, `SetMotorSpeed`) + the Viper/Curiosity-vs-TurtleBot table.
- `reference/sensors.md` — chassis-mounted camera / lidar variants (also see
  `skills/feature/sensor/camera/SKILL.md` and
  `skills/feature/sensor/manager/SKILL.md`).
- `reference/api.md` — full API contract (allowed classes/methods/constants).
- **SCM deformable terrain variant**: replace the rigid ground with a
  `veh.SCMTerrain` on the same system — see
  `skills/feature/vehicle/terrain/SKILL.md` (rover wheels are rigid
  built-ins, so NO tire-type configuration is required).

## Skill Dependencies

- `skills/baseline/system/SKILL.md`: `ChSystemNSC` + Bullet collision.
- `skills/feature/contact/SKILL.md`: NSC contact materials.
- `skills/baseline/render/SKILL.md`: headless sensor-cam render policy + loop.
- `skills/feature/sensor/camera/SKILL.md`, `skills/feature/sensor/manager/SKILL.md`: chassis-mounted camera / lidar variants.
- `skills/feature/vehicle/terrain/SKILL.md`: SCM deformable-terrain variant.

# Chassis-mounted sensors (camera / lidar)

Part of the rover skill — read when the plan mounts an on-board camera or lidar
on the rover chassis. For the full sensor filter graphs see
`skills/feature/sensor/camera/SKILL.md` and
`skills/feature/sensor/manager/SKILL.md`.

## Sensor variants (chassis-mounted camera / lidar)

When the plan needs an on-board camera or lidar, add a `sens.ChSensorManager`
and mount the sensor on the chassis body via an offset pose
(cross-reference `skills/feature/sensor/camera/SKILL.md` and
`skills/feature/sensor/manager/SKILL.md` for the full filter graph). The
mount body is always `rover.GetChassis().GetBody()`. The sensor filter chain +
buffer access is scored core (never review-only):

```python
import pychrono.sensor as sens

manager = sens.ChSensorManager(system)
manager.scene.AddPointLight(chrono.ChVector3f(2, 2.5, 100),
                            chrono.ChColor(1, 1, 1), 500.0)

# Camera mounted on the rover chassis, looking forward/down.
offset_pose = chrono.ChFramed(chrono.ChVector3d(1.0, 0, 1.45),
                              chrono.QuatFromAngleAxis(0.2, chrono.ChVector3d(0, 1, 0)))
cam = sens.ChCameraSensor(
    rover.GetChassis().GetBody(),   # attach to chassis
    15,                             # update rate (Hz)
    offset_pose,
    720, 480,                       # width, height
    1.408,                          # FOV (rad)
)
cam.SetName("Third Person POV")
cam.PushFilter(sens.ChFilterSave())     # scored core — save the frames
manager.AddSensor(cam)
```

A **lidar** mounts the same way (`rover.GetChassis().GetBody()` + offset pose)
with `sens.ChLidarSensor(...)` and `ChFilterPCfromDepth` / `ChFilterDIAccess`
filters; see `skills/feature/sensor/manager/SKILL.md`.

When a sensor manager is present, call `manager.Update()` inside the loop (once
per physics step, alongside `rover.Update()` for Viper/Curiosity), before
`DoStepDynamics`.

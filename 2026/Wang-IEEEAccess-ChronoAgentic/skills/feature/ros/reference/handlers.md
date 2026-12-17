Part of the ros skill — read when you need the exact constructor for a specific
`ChROS*Handler` or the fused-IMU recipe.

## Handler Registry Table

All constructors verified against the 9.0.0 build via
`help(chros.ChROS*Handler)`; NOT re-verified on 10.0 — an earlier 10.0.0 build
changed several built-in constructors, so introspect + execution-test each one
on the active runtime first (see the 10.0 handler-compatibility note in
`../SKILL.md`). `rate` is a physical Hz (e.g. `25`), independent
of `time_step`. Topics are typically `~/...` (node-namespaced).

| Handler | Construction | Binds to | Topic / direction |
|---|---|---|---|
| Clock | `ChROSClockHandler()` *(opt `(rate, topic)`)* | sim time | `/clock` (pub) |
| Body | `ChROSBodyHandler(rate, body, topic)` | a `ChBody` | pose/twist (pub) |
| TF | `ChROSTFHandler(rate)` + `.AddTransform(parent, parentName, child, childName)` | body→body frames | `/tf` (pub) |
| Driver inputs | `ChROSDriverInputsHandler(rate, driver, topic)` | a `ChDriver` | **SUBSCRIBES** throttle/steer/brake |
| Camera | `ChROSCameraHandler(rate, cam, topic)` | `ChCameraSensor` | image (pub) |
| Lidar | `ChROSLidarHandler(lidar, topic)` *(opt `rate` first; opt msg-type last)* | `ChLidarSensor` | point cloud / laser scan (pub) |
| GPS | `ChROSGPSHandler(gps, topic)` *(opt `rate` first)* | `ChGPSSensor` | NavSatFix (pub) |
| Accelerometer | `ChROSAccelerometerHandler(acc, topic)` *(opt `rate` first)* | `ChAccelerometerSensor` | accel (pub) |
| Gyroscope | `ChROSGyroscopeHandler(gyro, topic)` *(opt `rate` first)* | `ChGyroscopeSensor` | angular rate (pub) |
| Magnetometer | `ChROSMagnetometerHandler(mag, topic)` *(opt `rate` first)* | `ChMagnetometerSensor` | mag field (pub) |
| IMU (fused) | `ChROSIMUHandler(rate, topic)` + `.SetAccelerometerHandler/.SetGyroscopeHandler/.SetMagnetometerHandler(...)` | the 3 IMU sub-handlers | `sensor_msgs/Imu` (pub) |
| Viper motor | `ChROSViperDCMotorControlHandler(rate, viper_driver, topic)` | `ViperDCMotorControl` | rover motor cmds |
| **Custom** | subclass `chros.ChROSHandler` (see recipe) | anything | your topic |

`ChROSLidarHandler` accepts a final message-type arg:
`chros.ChROSLidarHandlerMessageType_LASER_SCAN` or
`...MessageType_POINT_CLOUD2` (default). All the C++ sensor/body/TF handlers go
through **`RegisterHandler`**; a Python `ChROSHandler` subclass goes through
**`RegisterPythonHandler`** (only `ChROSPythonManager` has it).

## IMU fused handler

The accel/gyro/mag handlers can be registered standalone AND fed into a fused
`ChROSIMUHandler`, which publishes one `sensor_msgs/Imu` message:

```python
acc_handler  = chros.ChROSAccelerometerHandler(acc, "~/output/accelerometer/data")
gyro_handler = chros.ChROSGyroscopeHandler(gyro, "~/output/gyroscope/data")
mag_handler  = chros.ChROSMagnetometerHandler(mag, "~/output/magnetometer/data")
ros_manager.RegisterHandler(acc_handler)
ros_manager.RegisterHandler(gyro_handler)
ros_manager.RegisterHandler(mag_handler)

imu_handler = chros.ChROSIMUHandler(100, "~/output/imu/data")
imu_handler.SetAccelerometerHandler(acc_handler)
imu_handler.SetGyroscopeHandler(gyro_handler)
imu_handler.SetMagnetometerHandler(mag_handler)
ros_manager.RegisterHandler(imu_handler)
```

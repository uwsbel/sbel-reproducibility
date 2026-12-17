Part of the ros skill — read when the prompt names one of these canonical ROS demos but leaves parameters unspecified; reproduce these standard values instead of inventing.

# Canonical per-demo ROS anchors

Exact handler **constructors** (rate/arg order/message types) live in
`reference/handlers.md` — do NOT duplicate them here; this file is the scene shape
+ the load-bearing default values a vague prompt would otherwise force you to invent.

System is `ChSystemNSC` and `time_step = 1e-3` in all three demos. `ChROSClockHandler()`
is registered FIRST in every demo. `ros_manager = chros.ChROSPythonManager()`, then
`Initialize()` once after all registration, `Update(time, time_step)` once per step.

---

## handler — plain MBS + custom Python handler

Composes with: `baseline/system`, `baseline/bodies` (+ `baseline/render` for the
review camera). No sensor, no vehicle.

- BASE scene: `floor = ChBodyEasyBox(10,10,1, 1000, True,True, phys_mat)` at
  `(0,0,-1)`, `SetFixed(True)`, `SetName("base_link")`; `box = ChBodyEasyBox(1,1,1,
  1000,...)` at `(0,0,5)`, tilted `QuatFromAngleAxis(.2, (1,0,0))`, `SetName("box")`.
  `phys_mat = ChContactMaterialNSC()` with `SetFriction(0.5)`.
- Handlers: clock; `ChROSBodyHandler(25, box, "~/box")`;
  `ChROSTFHandler(30)` with `AddTransform(floor, "base_link", box, "box")` (the two
  named bodies); custom handler via `RegisterPythonHandler`.
- Custom `MyCustomHandler(chros.ChROSHandler)`: `super().__init__(1)` (1 Hz);
  topic `"~/my_topic"`; `Initialize` does `interface.GetNode().create_publisher(MsgType,
  topic, 1)`; `Tick` publishes a self-incrementing counter (`self.ticker += 1`).
  Message type varies by turn: `Int64` (truth1/3) vs `String` (truth2).
- `time_end = 30`. Plain-MBS loop: `DoStepDynamics` → `time = sys.GetChTime()` →
  `ros_manager.Update` → `ChRealtimeStepTimer().Spin(time_step)`.
- `def main()` + `if __name__ == "__main__": main()`.

---

## sensros — sensor rig (no vehicle)

- Body flags (truth-form, do NOT "fix"): the spun `ground_body` and the mesh body are
  `SetFixed(False)` with `SetMass(0)` and driven via `SetAngVelParent` — keep that exact
  combination even though it looks odd; swapping to `SetFixed(True)` cost ~20-25/turn.
- Do NOT inject `SetLag(0)` / `SetCollectionWindow(...)` on sensors the truth configures
  without them; mirror the truth's constructor-only style here.

Composes with: `feature/sensor/manager`, `feature/sensor/camera` (+ lidar/GPS/IMU
setup). No vehicle.

- BASE scene: visual-only HMMWV chassis mesh body (`hmmwv/hmmwv_chassis.obj`, mass 0)
  for looks, plus a `ground_body = ChBodyEasyBox(1,1,1,1000, False,False)` (mass 0) that
  CARRIES all sensors. `sens_manager = sens.ChSensorManager(sys)`; 4 point lights along
  x at z=100. Shared `offset_pose = ChFramed((-8,0,2), QuatFromAngleAxis(.2,(0,1,0)))`.
- Sensors on `ground_body` (each `SetName` + its access filter, see `feature/sensor`):
  camera 30 Hz (1280×720, fov 1.408), lidar 5 Hz, GPS 10 Hz
  (`gps_reference = (-89.4, 433.07, 260.)`), accelerometer/gyroscope/magnetometer 100 Hz,
  all with `ChNoiseNone()`.
- sensros parameters DIFFER from the standalone camera/lidar demos — do NOT reuse those
  anchors here: mesh transform scale is `ch.ChMatrix33d(1)` (NOT 2); the lidar is the
  SHORT positional ctor `sens.ChLidarSensor(ground_body, 5., offset_pose, 90, 300,
  2*ch.CH_PI, ch.CH_PI/12, -ch.CH_PI/6, 100., 0)` — **90 horizontal samples** (not 800) —
  and pushes `sens.ChFilterVisualizePointCloud(1280, 720, 1)` plus its XYZI access filter.
- Call `sens_manager.Update()` ONCE before the loop (after all sensors are added), in
  addition to the per-step call inside the loop — the truth has both.
- Handlers: clock; `ChROSCameraHandler(cam.GetUpdateRate()/4, cam, "~/output/camera/data/image")`;
  `ChROSLidarHandler(lidar, "~/output/lidar/data/pointcloud")`;
  `ChROSGPSHandler`, accel/gyro/mag handlers (kept in vars), then fused
  `ChROSIMUHandler(100, "~/output/imu/data")` with `SetAccelerometerHandler` /
  `SetGyroscopeHandler` / `SetMagnetometerHandler`. Topics all `~/output/<sensor>/data...`.
  Turns 2/3 ADD a 2D lidar published as `LASER_SCAN` to `"~/output/lidar2d/data/scan"`.
- `time_end = 100`. Motion: `ground_body.SetAngVelParent((0,0,0.1))` so sensors see
  motion. Sensor loop: `time = sys.GetChTime()` → `sens_manager.Update()` →
  `ros_manager.Update` → `DoStepDynamics`.

---

## vehros — wheeled vehicle + terrain over ROS

Composes with: `feature/vehicle/wheeled_vehicle`, `feature/vehicle/terrain`,
`feature/vehicle/driver` (+ `baseline/render` for the headless loop,
+ `feature/sensor/manager` for the turn-3 lidar).

- BASE scene: `HMMWV_Full()`, `SetContactMethod(ChContactMethod_NSC)`,
  chassis collision NONE, `SetInitPosition(ChCoordsysd((0,0,1.6), QUNIT))`, engine
  SHAFTS, transmission AUTOMATIC_SHAFTS, drive AWD, steering PITMAN_ARM, tire TMEASY,
  `SetTireStepSize(1e-3)`. `RigidTerrain(hmmwv.GetSystem())`, one
  `AddPatch(patch_mat, CSYSNORM, 100, 100)`, `patch_mat` friction 0.9 / restitution 0.01.
  `driver = veh.ChDriver(hmmwv.GetVehicle())`.
- Handlers: clock; `ChROSDriverInputsHandler(25, driver, "~/input/driver_inputs")`
  (SUBSCRIBE — inputs applied via driver); `ChROSBodyHandler(25, hmmwv.GetChassisBody(),
  "~/output/hmmwv/state")`. Turn 3 ADDS a lidar (`ChSensorManager(hmmwv.GetSystem())`) +
  `ChROSLidarHandler(lidar, "~/output/lidar/data/pointcloud")`.
- `time_end = 30`. `hmmwv.GetVehicle().EnableRealtime(True)`. Vehicle loop:
  `driver.GetInputs` → Synchronize(driver/terrain/hmmwv) → Advance(driver/terrain/hmmwv)
  → `ros_manager.Update` LAST. Do NOT also call `DoStepDynamics` (the wrapper Advance
  steps the system). Turns 2/3 add the sensor-camera render block.

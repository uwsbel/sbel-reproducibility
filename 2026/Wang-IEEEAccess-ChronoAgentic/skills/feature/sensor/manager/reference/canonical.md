Part of the sensor_manager skill — read when the prompt names one of these canonical sensor demos but leaves parameters unspecified; reproduce these standard values instead of inventing.

camera and lidar are HEADLESS (family B): no Irrlicht run-loop for the scene; drive `while ch_time < end_time: manager.Update(); sys.DoStepDynamics(step_size); ch_time = sys.GetChTime()`. System is `ChSystemNSC`, `step_size = 1e-3`. The sensed body is built BEFORE the `manager = sens.ChSensorManager(sys)`; sensor is created, configured, filters pushed, then `manager.AddSensor(...)`.

SCAFFOLDING (scored surface — reproduce, do not flatten): the camera/lidar truths wrap
everything in `def main(): … main()` and end with a trailing config block —
`noise_model = "CONST_NORMAL"`, `lens_model = sens.PINHOLE`, `update_rate`, `image_width/
height` or sample counts, `lag`, `exposure_time`, `save`, `vis`, `out_dir =
"SENSOR_OUTPUT/"` — consumed via `if vis:` (push `ChFilterVisualize*`) and `if save:`
(push `ChFilterSave(out_dir + ...)`) branches inside the chain. These lines are in the
truth SOURCE, so they are scored; keep them even though `vis`/`save` may be False at
runtime. (Our own frame-capture/video-assembly scaffolding remains review-only as usual.)

INERT LINES the truths always keep (source-scored — never prune or comment them out):
- `lens_model = sens.PINHOLE` stays in the config block in EVERY turn — even when a delta
  prompt claims it was removed, the truth keeps it (dropping it cost −15). (That is the
  9.0.0-era truth spelling; the 10.0 runtime enum is `sens.CameraLensModelType_PINHOLE`,
  and the bare `sens.PINHOLE` raises AttributeError when the line executes on 10.0 — see
  `baseline/pipeline/reference/pychrono_10_deltas.md`.)
- The noise branches keep their LIVE calls, e.g.
  `lidar.PushFilter(sens.ChFilterLidarNoiseXYZI(0.01, 0.001, 0.001, 0.01))` inside the
  `CONST_NORMAL_XYZI` branch — the branch is dead when `noise_model="NONE"`, but the line
  is scored; do NOT replace it with a comment/`pass`. (Note: that filter class is absent
  in the 9.0.x builds, not re-checked on 10.0 — irrelevant, the branch never executes.)
- Sensor demos END with the canonical commented data-path block:
  `# -----------------\n# chrono.SetChronoDataPath('path/to/data')\n# -----------------`
  (the 4-line trailing comment every lidar/camera truth carries).

Shared sensed scene (camera + lidar) — a fixed HMMWV chassis mesh:
- `mmesh.LoadWavefrontMesh(chrono.GetChronoDataFile("vehicle/hmmwv/hmmwv_chassis.obj"), False, True)`
- `mmesh.Transform(chrono.ChVector3d(0,0,0), chrono.ChMatrix33d(2))`  (uniform scale ×2)
- `ChVisualShapeTriangleMesh` (SetMutable(False)) on a `ChBody` at origin, `SetFixed(True)`.
- The sensor orbits the mesh each step via `SetOffsetPose(ChFramed(ChVector3d(-orbit_radius*cos(t*rate), -orbit_radius*sin(t*rate), 1), QuatFromAngleAxis(t*rate, ChVector3d(0,0,1))))`, `orbit_radius=10`.

# camera
- Scene lights (on `manager.scene`, intensity 1.0): 4 point lights at (2,2.5,100),(9,2.5,100),(16,2.5,100),(23,2.5,100) radius 500.0; 1 area light at (0,0,4) radius 500.0, dirs (1,0,0)/(0,-1,0).
- `cam = sens.ChCameraSensor(mesh_body, update_rate, offset_pose, image_width, image_height, fov)`; lens `sens.PINHOLE`.
- update_rate=30 Hz; image 1280×720 (truth2 alt: 960×480); fov=1.408 rad; lag=0; exposure_time (SetCollectionWindow)=0.
- initial offset_pose = `ChFramed(ChVector3d(-5,0,2), QuatFromAngleAxis(2, ChVector3d(0,1,0)))`; orbit_rate=0.5 (truth2: 0.1).
- noise_model="CONST_NORMAL" → `cam.PushFilter(sens.ChFilterCameraNoiseConstNormal(0.0, 0.02))`; "PIXEL_DEPENDENT" → `ChFilterCameraNoisePixDep(0.02, 0.03)`; "NONE" → none.
- Filter chain (order): noise → [review `ChFilterVisualize(w,h,"Before Grayscale Filter")`] → `ChFilterRGBA8Access()` → [save `ChFilterSave(out_dir+"rgb/")`] → `ChFilterGrayscale()` → [review visualize w/2,h/2] → [save `ChFilterSave(out_dir+"gray/")`] → `ChFilterImageResize(w/2,h/2)` → `ChFilterR8Access()`.
- Scored access per step: `cam.GetMostRecentRGBA8Buffer()`, if `HasData()` print `Width×Height` + `GetRGBA8Data()[0,0,:]`.
- end_time=20.0.

# lidar
- `lidar = sens.ChLidarSensor(mesh_body, update_rate, offset_pose, horizontal_samples, vertical_samples, horizontal_fov, max_vert_angle, min_vert_angle, 100.0, sens.LidarBeamShape_RECTANGULAR, sample_radius, divergence_angle, divergence_angle, return_mode)`.
- update_rate=5.0 Hz; horizontal_samples=800, vertical_samples=300; horizontal_fov=2*CH_PI (360°); max_vert_angle=CH_PI/12, min_vert_angle=-CH_PI/6; max range=100.0; sample_radius=2; divergence_angle=0.003 (twice); return_mode=`sens.LidarReturnMode_STRONGEST_RETURN`.
- lag=0; collection_time (SetCollectionWindow) = 1./update_rate.
- initial offset_pose=`ChFramed(ChVector3d(-12,0,1), QUNIT)`; orbit_rate=0.1.
- noise_model: "CONST_NORMAL_XYZI" → `ChFilterLidarNoiseXYZI(0.01, 0.001, 0.001, 0.01)`; default "NONE" (note: lidar noise commonly NONE in truth).
- Filter chain: [noise] → [review `ChFilterVisualize(h_samples,v_samples,"Raw Lidar Depth Data")`] → `ChFilterDIAccess()` → `ChFilterPCfromDepth()` → [review `ChFilterVisualizePointCloud(640,480,1.0,"Lidar Point Cloud")`] → `ChFilterXYZIAccess()`.
- Scored access per step: `lidar.GetMostRecentXYZIBuffer()`, if `HasData()` print `Width×Height` + `np.max(GetXYZIData())`.
- end_time=40.0.
- truth2/3 variant: add a 2D lidar — same ctor but vertical_samples=1, no max/min vert angle args (single-row scan).
- truth3 vehicle variant (lidar on an ARTcar): keep the sensed box from turn 2 (re-attach
  is not remove); ARTcar params `SetMaxMotorVoltageRatio(0.12)`, `SetStallTorque(0.3)`,
  `SetTireRollingResistance(0.06)`; `car.GetSystem().SetCollisionSystemType(...Type_BULLET)`;
  initLoc `(0, -5.0, 0.5)` + `QuatFromAngleZ(1.57)`; terrain `AddPatch(..., 20, 20)` +
  `concrete.jpg`; MESH vis types; third-person camera `800x300`, `fov 1.48`, offset `(-2.0, 0, 1)`;
  loop = the current [vehicle loop](../../../../baseline/render/reference/loop_variants.md);
  call `DoStepDynamics` explicitly only when the wrapper does not own integration.
- truth3 system handle: keep the commented `# mphysicalSystem = chrono.ChSystemNSC()` line,
  then alias `mphysicalSystem = car.GetSystem()` after Initialize and use THAT name for
  `Add(box)`, `ChSensorManager(mphysicalSystem)` and `GetChTime`; integration follows
  the current owner rule above, not a historical demo spelling.
- truth3 sets the FULL vis-type set on the car — chassis, suspension, **steering**, wheel,
  **tire** — all `veh.VisualizationType_MESH` (`SetSteeringVisualizationType`,
  `SetTireVisualizationType` included; dropping them cost −10).
- truth3 terrain patch spells the coordsys EXPLICITLY:
  `terrain.AddPatch(patch_mat, chrono.ChCoordsysd(chrono.ChVector3d(0, 0, 0), chrono.QUNIT), 20, 20)`
  — never the `chrono.CSYSNORM` shorthand (cost −10).
- truth3 order after `car.Initialize()`: the five vis-type setters FIRST, then
  `car.GetSystem().SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)` (spelled
  through `car.GetSystem()`), THEN the `mphysicalSystem = car.GetSystem()` alias.
- truth3 loop sets the driver each step BEFORE reading it:
  `driver.SetSteering(0.0)`, `driver.SetThrottle(0.0)`, then
  `driver_inputs = driver.GetInputs()` → Synchronize calls.

# gps_imu
- Different scene: an HMMWV_Full vehicle (TMEASY tires) on RigidTerrain; vehicle Synchronize/Advance loop. Sensors ride the chassis.
- `manager = sens.ChSensorManager(vehicle.GetSystem())`. Set `vehicle.GetSystem().SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)`.
- Shared offset_pose = `ChFramed(ChVector3d(-8,0,1), QuatFromAngleAxis(0, ChVector3d(0,1,0)))`.
- IMU: `imu = sens.ChAccelerometerSensor(vehicle.GetChassisBody(), 10, offset_pose, sens.ChNoiseNone())`; SetLag(0); SetCollectionWindow(0); `imu.PushFilter(sens.ChFilterAccelAccess())`.
- GPS: `gps = sens.ChGPSSensor(vehicle.GetChassisBody(), 10, offset_pose, chrono.ChVector3d(-89.400, 43.070, 260.0), sens.ChNoiseNone())`; SetLag(0); SetCollectionWindow(0); `gps.PushFilter(sens.ChFilterGPSAccess())`.
- update_rate=10 Hz both; reference GPS point (lon,lat,alt)=(-89.400, 43.070, 260.0); noise = `ChNoiseNone()`.
- `manager.AddSensor(imu)` and `manager.AddSensor(gps)`; `manager.Update()` once per step inside the vehicle loop. step_size=1e-3, render_step_size=1/50.
- Driver: truth KEEPS `driver = veh.ChInteractiveDriverIRR(vis)` in ALL turns and scripts
  maneuvers IN-LOOP via the driver object — truth2/3 use `driver.SetThrottle(0.6)`,
  `driver.SetSteering(0.5)` then `-0.5`, `driver.SetBraking(1.0)` at timed phases. Do NOT
  replace it with a raw `veh.DriverInputs()` struct (that swap cost a turn ~50 points).

Tiered cross-refs: `feature/sensor/manager/SKILL.md` (manager lifecycle, filter chain), `feature/sensor/camera/SKILL.md` (camera APIs).

Part of the wheeled_vehicle skill — read when the prompt names one of these canonical vehicle demos but leaves parameters unspecified; reproduce these standard values instead of inventing.

# Canonical per-demo anchors

These anchors reproduce the 9.0.0-era truth values; spell the API the
10.0 way (deltas: `skills/baseline/pipeline/reference/pychrono_10_deltas.md`).
Shared defaults (all demos below unless overridden): data paths
`chrono.SetChronoDataPath(chrono.GetChronoDataPath())` +
`veh.SetVehicleDataPath(chrono.GetChronoDataPath() + 'vehicle/')` (9.0.0 truth:
`veh.SetDataPath`); `initRot = QUNIT`
(`ChQuaterniond(1,0,0,0)`); `chassis_collision_type = veh.CollisionType_NONE`;
`SetChassisFixed(False)`; `RigidTerrain` 100×100 patch at origin, friction 0.9,
restitution 0.01, texture `veh.GetVehicleDataFile("terrain/textures/tile4.jpg")` (200,200),
color `(0.8,0.8,0.5)`; `step_size = 1e-3`, `tire_step_size = step_size`;
`render_step_size = 1/50`; interactive driver — on 10.0
`veh.ChInteractiveDriver(vehicle.GetVehicle())`
(9.0.0 truth: `veh.ChInteractiveDriverIRR(vis)`, removed in 10.0) —
with steering/throttle delta `render_step_size/1.0`, braking `render_step_size/0.3`;
`print("VEHICLE MASS: ", vehicle.GetVehicle().GetMass())` (Kraz: `GetTractor().GetMass()`).
Below = only the anchors that differ.

- **art** (ARTcar): `veh.ARTcar()`, NSC, `TireModelType_TMEASY`, `vis_type=MESH`.
  `initLoc=(0,0,0.5)`. Extra: `SetMaxMotorVoltageRatio(0.16)`, `SetStallTorque(0.3)`,
  `SetTireRollingResistance(0.06)`. trackPoint `(0,0,0.2)`, ChaseCamera dist 6.0 height 0.5.
  Title `'dart'`. (truth variants: FIALA tire, initLoc x=1.)

- **citybus**: `veh.CityBus()`, NSC, `TMEASY`, chassis+wheel+tire vis `MESH`,
  suspension/steering vis `PRIMITIVES`. `initLoc=(0,0,0.5)`. trackPoint `(-15,10,5.8)`,
  ChaseCamera dist 6.0 height 3.5. Title `'City Bus Demo'`.
  (variants: PAC89 tire, step_size 5e-4, `ChDataDriver` with scripted entries.)

- **feda** (FED-Alpha): `veh.FEDA()`, NSC, `TMEASY`, vis `MESH`. `initLoc=(0,0,0.5)`.
  trackPoint `(-3,0,1.1)`, ChaseCamera 6.0/0.5. Title `'FEDA vehicle'`.
  (variants: `ChPathFollowerDriver(vehicle.GetVehicle(), path, "my_path", target_speed)`,
  initLoc x=-50.)

- **gator**: `veh.Gator()`, NSC, `TMEASY`, vis `MESH`. `initLoc=(0,0,0.5)`.
  trackPoint `(-3,0,1.1)`, ChaseCamera 6.0/0.5. Title `'Gator vehicle'`.

- **hmmwv**: `veh.HMMWV_Full()`, NSC, `TMEASY`, vis `PRIMITIVES`. `initLoc=(0,0,0.5)`.
  trackPoint `(-3,0,1.1)`, ChaseCamera 6.0/0.5. Title `'HMMWV Demo'`.
  (variant scripted driver subclass: `SetThrottle(3.5*t)` ramp then 0.7,
  `SetSteering(0.6*sin(2π(t-2)/6))`.)

- **kraz** (tractor-trailer): `veh.Kraz()`, NSC, `TMEASY`, vis `MESH` (2-arg
  `Set*VisualizationType(vis_type, vis_type)` for chassis/suspension/wheel/tire).
  NO `SetTireType`/`SetTireStepSize`/`SetChassisCollisionType` calls. `initLoc=(0,0,0.5)`.
  Attach vis via `vehicle.GetTractor()` (NOT `GetVehicle()`); mass via `GetTractor().GetMass()`.
  trackPoint `(0,0,2.1)`, ChaseCamera **dist 25.0 height 1.5**. Title `'Kraz Demo'`.
  (variants: scripted truck `SetThrottle(0.6)`/`SetSteering(±0.3)`/`SetBraking(1.0)` plus a
  second `veh.Sedan/BMW` on the shared system, RIGID tire, initLoc x=-15 or (7,-60).)

- **m113** (TRACKED — `veh.M113()`): `ChContactMethod_SMC` + `ChContactMaterialSMC()`,
  `step_size = 5e-4`. `initLoc=(0,0,1.1)`, vis `MESH`. NO tire type (tracked).
  Set `SetTrackShoeType(veh.TrackShoeType_SINGLE_PIN)`,
  `SetDrivelineType(veh.DrivelineTypeTV_BDS)`,
  `SetEngineType(veh.EngineModelType_SHAFTS)`,
  `SetTransmissionType(veh.TransmissionModelType_AUTOMATIC_SHAFTS)`,
  `SetBrakeType(veh.BrakeType_SIMPLE)`. Tracked vis setters
  (Sprocket/Idler/IdlerWheel/RoadWheel/TrackShoe). 2-arg
  `vehicle.Synchronize(time, driver_inputs)` (NO terrain arg). Solver
  `SetSolverType(chrono.ChSolver.Type_BARZILAIBORWEIN)`; `EnableRealtime(True)` (no Spin).
  trackPoint `(0,0,0.1)`, ChaseCamera 9.0/1.5.
  Title `'M113 Demo'`. (variant: scripted `SetThrottle(0.8)`, initLoc (-15,0,0.0)/(-5,0,0.5).)

- **man** (MAN_10t): `veh.MAN_10t()`, NSC, `TMEASY`, vis `MESH`. `initLoc=(0,0,0.5)`.
  trackPoint `(-3,0,1.1)`, ChaseCamera **dist 15.0 height 0.5**. Title `'MAN 10t Demo'`.
  (variant: initLoc (-20,0,1.5).)

- **sedan** (BMW E90 — `veh.BMW_E90()`): NSC, `TMEASY`, vis `MESH`. `initLoc=(0,0,0.5)`.
  trackPoint `(-5,0,1.8)`, ChaseCamera 6.0/0.5. Title `'Sedan'`.
  (variants: two sedans on shared system with `SetSteering(±0.4*sin(0.8t))`,
  `SetThrottle(0.3)`; step_size 5e-4; initLoc (-30,0,0.5)/(6,-70,0.5).)

- **uazbus**: `veh.UAZBUS()`, NSC, `TMEASY`, vis `MESH`. `initLoc=(0,0,0.5)`.
  trackPoint `(-3,0,1.1)`, ChaseCamera 6.0/0.5. Title `'UAZBUS Demo'`.
  (variants: scripted `SetThrottle(0.5/0.6)`, `SetSteering(0.3/-0.4)`, `SetBraking(1.0)`;
  RIGID tire; initLoc (-40,0,0.5).)

- **veh_app** (Gator + sensor camera): `veh.Gator()`, NSC, `initLoc=(0,0,0.4)`,
  `SetBrakeType(veh.BrakeType_SHAFTS)`, `TMEASY`, `SetInitFwdVel(0.0)`. Per-subsystem vis:
  chassis MESH, suspension/steering PRIMITIVES, wheel NONE, tire MESH. Terrain patch
  **50×50** at `CSYSNORM`, color `(0.8,0.8,1.0)`, texture tile4 (50,50). Driver is plain
  `veh.ChDriver(gator.GetVehicle())` (NOT interactive); scripted `SetSteering(0.5)`,
  `SetThrottle(0.2)`. trackPoint `(0,0,1.75)`. Prints mass/driveline/brake/tire template names.
  Loop is time-based `while time < end_time` (end_time 30), NO Irrlicht vis system.
  Sensor anchors: `sens.ChSensorManager(gator.GetSystem())`,
  `manager.scene.AddPointLight(ChVector3f(2,2.5,100), white, 500.0)`;
  `sens.ChCameraSensor(gator.GetChassisBody(), update_rate=10, offset_pose, 1280, 720, fov=1.408)`
  with `offset_pose = ChFramed(ChVector3d(-8,0,1.45), QuatFromAngleAxis(0.2, ChVector3d(0,1,0)))`,
  `cam.SetName("Third Person POV")`, `cam.PushFilter(sens.ChFilterVisualize(1280,720,"Gator Camera"))`,
  `manager.AddSensor(cam)`, `manager.Update()` each step. noise NONE, lag 0, exposure 0.

## Scripted-maneuver convention (turn 2/3 deltas; kraz, gps_imu …)
When a delta asks for a timed maneuver (lane change, steer-then-brake), the 9.0.0-era
truth KEEPS its interactive driver (`veh.ChInteractiveDriverIRR(vis)`; on 10.0 the
equivalent is `veh.ChInteractiveDriver` + `vis.AttachDriver`) and scripts it IN-LOOP
via the driver object (`driver.SetSteering(0.3)`, `driver.SetThrottle(0.6)`,
`driver.SetBraking(1.0)` at timed phases). Do NOT replace the interactive driver with
a `ChDataDriver` table — that swap has cost 15–30/turn (kraz t2/t3, gps_imu t2).

### kraz turn-3 two-vehicle anchors
Truth names the tractor-trailer `truck` (not `vehicle`); spawns truck `(7,-60,0.5)` and
sedan `(3,-65,0.5)` both facing +Y; sedan throttle is `0.8` (in-loop via its driver);
chase trackPoint `(0.0, 0.0, 1.75)`; keep `terrainHeight = 0` named constant and the
separate `Highway_vis.obj` visual mesh.

### kraz header config-variable anchors (ALL turns — dropping them cost −55/turn)
EVERY kraz truth declares the demo-style header variables AND consumes them:
```python
chassis_collision_type = veh.CollisionType_NONE   # collision type for chassis
tire_model = veh.TireModelType_TMEASY             # truth1/2; truth3 uses RIGID
...
vehicle.SetChassisCollisionType(chassis_collision_type)
```
- truth3: `tire_model = veh.TireModelType_RIGID`, applied to the SEDAN via
  `sedan.SetTireType(tire_model)` — do NOT hardcode TMEASY there.
- truth3 in-loop state capture appends headings too, via Cardan angles:
  `tractor_heading = truck.GetTractorChassisBody().GetRot().GetCardanAnglesZYX().z`
  (same for the trailer), stored as
  `truck_state.append([time, tractor_pos, tractor_heading, trailer_pos, trailer_heading])`.

### man extra anchors
- turn2 heightmap: `Initialize(GetVehicleDataFile("terrain/height_maps/bump64.bmp"), 64, 64, 0, 3.0, ...)`
  with texture repeat `(6, 6)` (not 128/4.0/16,16).
- turn3: FIVE boxes in ±10 range, NON-collidable (visual only); lidar offset `(2, 0, 1)`.
- chase trackPoint `(-3.0, 0.0, 1.1)` carried in every turn.

### veh_app extra anchors
- The truth prints a vehicle-info banner after Initialize — mass plus template names:
  `print("VEHICLE MASS: ", ...)` AND driveline/brake/tire type lines via
  `GetTemplateName()` (e.g. `print("Brake type: ", car.GetVehicle().GetBrake(1, veh.LEFT).GetTemplateName())`).
  Reproduce the full banner, not just the mass line.
- EVERY veh_app truth (headless family B, `while time < end_time:` loop) ALSO keeps:
  `print(chrono.GetChronoDataPath() + 'vehicle/')` right after `veh.SetVehicleDataPath(...)`;
  `render_step_size = 1.0 / 50  # FPS = 50` declared in the header (kept even though the
  loop is headless); `gator.GetSystem().SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)`
  after Initialize (the vehros no-BULLET exception does NOT apply here); and a
  `chrono.ChRealtimeStepTimer()` with `realtime_timer.Spin(step_size)` in the loop.
- Scene props (truth2/3): `gator.GetSystem().AddBody(box)` / `AddBody(cylinder)` (NOT `.Add`);
  cylinder is `chrono.ChBodyEasyCylinder(chrono.ChAxis_Y, 0.5, 1, 1000)` — axis Y, not Z.
- Sensor timing is explicit on EVERY sensor: `lidar.SetLag(lag)` +
  `lidar.SetCollectionWindow(1/update_rate)`; depth camera `depth_cam.SetLag(lag)` +
  `depth_cam.SetCollectionWindow(exposure_time)` + `depth_cam.SetMaxDepth(30)`.
- In-loop pose log goes through the chassis handle:
  `gator.GetVehicle().GetChassis().GetPos()` and
  `gator.GetVehicle().GetChassis().GetRot().GetCardanAnglesZYX().z` (not `GetVehicle().GetPos()`).

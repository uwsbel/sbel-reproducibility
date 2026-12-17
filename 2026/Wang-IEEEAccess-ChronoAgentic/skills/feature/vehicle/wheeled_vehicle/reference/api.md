Part of the wheeled_vehicle skill — read when you need the full API contract: every allowed constructor, the forbidden constructs, and the complete enum/constant list.

# API Contract

Allowed constructors (all catalog wrappers verified present on 10.0, `pychrono10`):
- `veh.HMMWV_Full()`
- `veh.HMMWV_Reduced(sys)`
- `veh.BMW_E90()`   (sedan)
- `veh.CityBus()`
- `veh.FEDA()`
- `veh.Gator()`
- `veh.Kraz()`      (vis attaches via `vehicle.GetTractor()`)
- `veh.UAZBUS()`
- `veh.ARTcar()`
- `veh.MAN_10t()`
- `veh.M113()`      (tracked; see reference/tracked_m113.md)
- `veh.WheeledVehicle(json_path, chrono.ChContactMethod_SMC)` for standalone
- `veh.WheeledVehicle(sysMBS, json_path)` for shared-system

Data files: use `veh.GetVehicleDataFile(path)` and `veh.SetVehicleDataPath(path)`
(**NOT** `GetDataFile` / `SetDataPath`; neither exists on 10.0, the default
runtime — they are the 9.0.0-era names the truth demos use; see
`skills/baseline/pipeline/reference/pychrono_10_deltas.md`).

Forbidden constructs:
- `veh.GetDataFile(...)`   (AttributeError on 10.0; use `veh.GetVehicleDataFile`)
- `veh.SetDataPath(...)`   (AttributeError on 10.0; use `veh.SetVehicleDataPath`)
- `veh.HMMWV_Full(sys)`
- `veh.CityBus(sys)`
- `veh.FEDA(sys)`
- `veh.WheeledVehicle(sysMBS, json_path, chrono.ChContactMethod_SMC)`
- `assert vehicle.GetSystem() is sysMBS`
- a fresh `veh.BMW_E90()` (or any wrapper) for a SECOND vehicle sharing the scene;
  use `veh.BMW_E90(mainveh.GetSystem())` instead (**orphan-system** bug)
- substituting a different catalog vehicle for the one the prompt names

Common constants and methods:
- `chrono.ChContactMethod_NSC`   (default for rigid-terrain catalog vehicles)
- `chrono.ChContactMethod_SMC`   (SCM / deformable scenes)
- `chrono.ChCollisionSystem.Type_BULLET`   (set on `vehicle.GetSystem()` after Initialize)
- `chrono.ChRealtimeStepTimer()` + `.Spin(step_size)`   (real-time scored-core loop)
- `chrono.VisualizationType_MESH`        (10.0: `chrono.*`; 9.0.0-era truths: `veh.*`)
- `chrono.VisualizationType_PRIMITIVES`
- `veh.EngineModelType_SHAFTS`
- `veh.EngineModelType_SIMPLE`
- `veh.EngineModelType_SIMPLE_MAP`
- `veh.TransmissionModelType_AUTOMATIC_SHAFTS`
- `veh.TransmissionModelType_AUTOMATIC_SIMPLE_MAP`
- `veh.DrivelineTypeWV_FWD`
- `veh.DrivelineTypeWV_RWD`
- `veh.DrivelineTypeWV_AWD`
- `veh.SteeringTypeWV_PITMAN_ARM`
- `veh.TireModelType_RIGID`
- `veh.TireModelType_RIGID_MESH`
- `veh.TireModelType_TMEASY`
- `veh.TireModelType_PAC02`
- `veh.TireModelType_FIALA`
- `veh.CollisionType_NONE`
- `veh.CollisionType_PRIMITIVES`
- `veh.CollisionType_MESH`

Tracked (M113) only:
- `veh.TrackShoeType_SINGLE_PIN`
- `veh.DrivelineTypeTV_BDS`
- `veh.BrakeType_SIMPLE`
- `chrono.ChSolver.Type_BARZILAIBORWEIN`   (set via `system.SetSolverType(...)`)

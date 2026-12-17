Part of the wheeled_vehicle skill — read when the scene uses the M113 (a TRACKED vehicle, not wheeled).

# Tracked Vehicle (M113)

The M113 is a TRACKED vehicle, not wheeled: it has no tires, no
`SetTireType`/`SetTireStepSize`, and uses a tracked visual system and a 2-arg
`Synchronize`. Truth (m113) configures it like this:

```python
vehicle = veh.M113()
vehicle.SetContactMethod(chrono.ChContactMethod_SMC)   # M113 truth uses SMC (build any patches with ChContactMaterialSMC)
vehicle.SetChassisFixed(False)
vehicle.SetTrackShoeType(veh.TrackShoeType_SINGLE_PIN)
vehicle.SetDrivelineType(veh.DrivelineTypeTV_BDS)
vehicle.SetEngineType(veh.EngineModelType_SHAFTS)
vehicle.SetTransmissionType(veh.TransmissionModelType_AUTOMATIC_SHAFTS)
vehicle.SetBrakeType(veh.BrakeType_SIMPLE)
vehicle.SetInitPosition(chrono.ChCoordsysd(init_loc, init_rot))
vehicle.Initialize()
# NO SetTireType — tracked vehicle has no tires.

vehicle.SetChassisVisualizationType(vis_type)
vehicle.SetTrackShoeVisualizationType(vis_type)
# (also SetSprocketVisualizationType / SetIdlerVisualizationType / SetRoadWheelVisualizationType)

vehicle.GetSystem().SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
# Tracked contact needs a stable solver — truth sets:
vehicle.GetSystem().SetSolverType(chrono.ChSolver.Type_BARZILAIBORWEIN)
```

The loop synchronizes the vehicle with a 2-arg `Synchronize` (no terrain
argument):

```python
# In the loop:
driver.Synchronize(time)
terrain.Synchronize(time)
vehicle.Synchronize(time, driver_inputs)   # 2-arg for tracked vehicles
```

## Tracked-only API constants

- `veh.TrackShoeType_SINGLE_PIN`
- `veh.DrivelineTypeTV_BDS`
- `veh.BrakeType_SIMPLE`
- `chrono.ChSolver.Type_BARZILAIBORWEIN`   (set via `system.SetSolverType(...)`)

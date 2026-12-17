Part of the wheeled_vehicle skill — read when you need the full per-wrapper setup recipe for HMMWV, City Bus, FEDA, or the Reduced HMMWV.

# Wrapper Vehicles

## HMMWV (Full Model)

```python
chrono.SetChronoDataPath(chrono.GetChronoDataPath())          # locate bundled Chrono assets
veh.SetVehicleDataPath(chrono.GetChronoDataPath() + 'vehicle/')  # locate vehicle data files (9.0.0: SetDataPath)

hmmwv = veh.HMMWV_Full()
hmmwv.SetContactMethod(chrono.ChContactMethod_NSC)   # NSC for rigid terrain; SMC only for SCM/deformable
hmmwv.SetChassisCollisionType(veh.CollisionType_NONE)
hmmwv.SetChassisFixed(False)                         # MANDATORY — fixed chassis won't move
hmmwv.SetInitPosition(chrono.ChCoordsysd(init_loc, init_rot))
hmmwv.SetTireType(veh.TireModelType_TMEASY)          # rigid terrain: RIGID or TMEASY; SCM needs TMEASY
hmmwv.SetTireStepSize(step_size)
hmmwv.Initialize()
system = hmmwv.GetSystem()
system.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)  # REQUIRED, after Initialize
print("VEHICLE MASS: ", hmmwv.GetVehicle().GetMass())               # report total vehicle mass
```

Powertrain setters (`SetEngineType` / `SetTransmissionType` / `SetDriveType` /
`SetSteeringType`) are OPTIONAL; most catalog wheeled truths omit them and use
the wrapper defaults. Only set them when the prompt names a specific powertrain.
When you do, the enum pairs truth uses are
`EngineModelType_SHAFTS` + `TransmissionModelType_AUTOMATIC_SHAFTS`, or
`EngineModelType_SIMPLE` + `TransmissionModelType_AUTOMATIC_SIMPLE_MAP`.

## City Bus

```python
bus = veh.CityBus()
bus.SetContactMethod(chrono.ChContactMethod_NSC)
bus.SetChassisCollisionType(veh.CollisionType_NONE)
bus.SetChassisFixed(False)
bus.SetInitPosition(chrono.ChCoordsysd(init_loc, init_rot))
bus.SetTireType(veh.TireModelType_TMEASY)
bus.SetTireStepSize(step_size)
bus.Initialize()
system = bus.GetSystem()
```

## FEDA

```python
feda = veh.FEDA()
feda.SetContactMethod(chrono.ChContactMethod_NSC)   # FEDA truth uses NSC (build patches with ChContactMaterialNSC)
feda.SetChassisCollisionType(veh.CollisionType_NONE)
feda.SetChassisFixed(False)
feda.SetInitPosition(chrono.ChCoordsysd(init_loc, init_rot))
feda.SetEngineType(veh.EngineModelType_SIMPLE_MAP)
feda.SetTransmissionType(veh.TransmissionModelType_AUTOMATIC_SIMPLE_MAP)
feda.SetTireType(veh.TireModelType_PAC02)
feda.SetTireStepSize(step_size)
feda.Initialize()
system = feda.GetSystem()
```

## Reduced HMMWV (Simpler Suspension)

```python
hmmwv = veh.HMMWV_Reduced(sys)
hmmwv.SetInitPosition(chrono.ChCoordsysd(init_loc, init_rot))
hmmwv.SetEngineType(veh.EngineModelType_SIMPLE)
hmmwv.SetTransmissionType(veh.TransmissionModelType_AUTOMATIC_SIMPLE_MAP)
hmmwv.SetDriveType(veh.DrivelineTypeWV_RWD)
hmmwv.SetTireType(veh.TireModelType_RIGID)
hmmwv.Initialize()
```

# Reference: Minimal Example + API Contract

Part of the sensor_manager skill — read when you want a copy-paste manager skeleton
or the allowed-API list.

## Minimal Example

The physical system and lighting values come from the plan and their owning skills.
No camera count, physics step or lighting magnitude is defaulted by this example.

```python
manager = sens.ChSensorManager(physical_system)
manager.scene.AddPointLight(light_position, light_color, light_range, constant_color)
# Configure each sensor's complete filter chain, then:
manager.AddSensor(sensor)
# Pump manager.Update() once per step in the physics owner's loop.
```

See [lighting](lighting.md) for light signatures/background types and
[loop variants](../../../../baseline/render/reference/loop_variants.md) for advancement.

## API Contract

allowed_classes:
- sens.ChSensorManager
- sens.ChLidarSensor
- sens.ChGPSSensor
- sens.ChAccelerometerSensor
- sens.ChNoiseNone
- sens.ChFilterDIAccess
- sens.ChFilterPCfromDepth
- sens.ChFilterXYZIAccess
- sens.ChFilterGPSAccess
- sens.ChFilterAccelAccess
- chrono.ChSystemNSC
- chrono.ChVector3f
- chrono.ChVector3d
- chrono.ChColor
- chrono.ChFramed
- chrono.QuatFromAngleAxis

allowed_methods:
- sens.ChSensorManager(physical_system)
- manager.scene.AddPointLight(chrono.ChVector3f, chrono.ChColor, float)
- manager.scene.AddRectangleLight(chrono.ChVector3f, chrono.ChColor, float, chrono.ChVector3f, chrono.ChVector3f)  # 9.0.x: AddAreaLight — see baseline/pipeline/reference/pychrono_10_deltas.md
- manager.Update()
- manager.AddSensor(sensor)

# Introspect-first (unverified vs the 9.0.0-era truth — confirm with help() before use):
# - manager.scene.AddDirectionalLight(...)   # absent on the 9.0.x builds; ADDED in 10.0
# - manager.scene.SetAmbientLight(...)
# - manager.scene.SetBackground(...)

allowed_constants:
- sens.LidarBeamShape_RECTANGULAR
- sens.LidarReturnMode_STRONGEST_RETURN

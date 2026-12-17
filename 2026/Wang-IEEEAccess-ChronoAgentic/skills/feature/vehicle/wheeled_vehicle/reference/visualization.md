Part of the wheeled_vehicle skill — read when you need the detailed per-subsystem visualization-type settings or chassis collision against scene props.

# Visualization Settings

Wrapper visualization type calls go after `Initialize()`:

```python
veh_obj.Initialize()
veh_obj.SetChassisVisualizationType(chrono.VisualizationType_MESH)
veh_obj.SetSuspensionVisualizationType(chrono.VisualizationType_PRIMITIVES)
veh_obj.SetSteeringVisualizationType(chrono.VisualizationType_PRIMITIVES)
veh_obj.SetWheelVisualizationType(chrono.VisualizationType_MESH)
veh_obj.SetTireVisualizationType(chrono.VisualizationType_MESH)
```

## Namespace: VisualizationType is `chrono.*`, CollisionType is `veh.*`

On the 10.0 runtime (`pychrono10`, verified by introspection)
`VisualizationType_*` lives on `chrono.*` while `CollisionType_*` stays on
`veh.*`. `veh.VisualizationType_*` and `chrono.CollisionType_*` do **NOT** exist
and raise `AttributeError`.

- Visualization types are `chrono.*`: `chrono.VisualizationType_PRIMITIVES`,
  `chrono.VisualizationType_MESH`, `chrono.VisualizationType_NONE`.
- Collision types are `veh.*`: `veh.CollisionType_NONE`,
  `veh.CollisionType_PRIMITIVES`, `veh.CollisionType_MESH`.

So `Set*VisualizationType(chrono.VisualizationType_MESH)` and
`SetChassisCollisionType(veh.CollisionType_NONE)`. Writing
`veh.VisualizationType_*` or `chrono.CollisionType_*` raises `AttributeError`.
(9.0.0-era back-catalog only: both enums lived on `veh.*` there.)

# Interactive driver

Create the driver with `veh.ChInteractiveDriver(hmmwv.GetVehicle())` on 10.0
(9.0.x `veh.ChInteractiveDriverIRR(vis)` was removed) — see
`skills/feature/vehicle/driver/SKILL.md`.

# Chassis collision

For wrapper chassis collision against scene props, keep the wrapper chassis
collision type as `veh.CollisionType_NONE` and add a primitive collision box to
the chassis body inline instead. Do not combine wrapper
`CollisionType_MESH`/`PRIMITIVES` with a manually welded sub-body collision.

```python
hmmwv.SetChassisCollisionType(veh.CollisionType_NONE)
hmmwv.Initialize()
chassis_body = hmmwv.GetChassisBody()
cmat = chrono.ChContactMaterialSMC(); cmat.SetFriction(0.7)
chassis_body.AddCollisionShape(
    chrono.ChCollisionShapeBox(cmat, 4.0, 2.0, 1.0),
    chrono.ChFramed(chrono.ChVector3d(0, 0, 0.4), chrono.QUNIT),
)
chassis_body.EnableCollision(True)
# After any post-initialize collision edits, bind once:
system.GetCollisionSystem().BindAll()
```

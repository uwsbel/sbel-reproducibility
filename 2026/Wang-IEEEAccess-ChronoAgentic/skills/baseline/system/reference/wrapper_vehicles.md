Part of the system skill — read when the scene is a wrapper-managed catalog vehicle (`HMMWV_Full`, `CityBus`, `FEDA`, etc.) and you need to know NOT to pre-create a system and the required construction order.

## When NOT to Use this skill

Do NOT use the system-creation skill for wrapper-managed vehicle scenes. The wrapper
vehicles `veh.HMMWV_Full`, `veh.CityBus`, and `veh.FEDA` create their
own `ChSystemSMC` internally; calling `chrono.ChSystemSMC()` (or
`ChSystemNSC()`) before the vehicle produces an orphan system that the
scene never renders or steps, and passing that pre-built
system to the wrapper (`HMMWV_Full(sys)`) segfaults during
`Initialize()` when the collision system is rebuilt. For those scenes:

1. Construct the wrapper first: `hmmwv = veh.HMMWV_Full()` (no-arg).
2. `hmmwv.Initialize()`.
3. Then take `system = hmmwv.GetSystem()` and use that for everything
   else (terrain, scene bodies, sensor manager).

See the `feature/vehicle/wheeled_vehicle` skill, specifically its "Hard rules:
system ownership and construction order" section, for the complete
required ordering. `HMMWV_Reduced` is the only wheeled-vehicle wrapper
that takes `sys` as a constructor argument; do not generalize that
signature.

Part of the wheeled_vehicle skill — read when the scene uses a custom JSON vehicle such as Polaris (`veh.WheeledVehicle` from JSON), or you need the chassis-init-height derivation and the post-`Initialize` footprint asserts.

# Custom JSON Vehicle (Polaris and similar)

For JSON vehicles such as `Polaris/Polaris.json`, do **NOT** call wrapper-only
methods such as `SetEngineType`, `SetTransmissionType`, or `SetTireType`.
Construct `veh.WheeledVehicle`, then explicitly read and initialize
powertrain and tire JSON files.

## Constructor: pick the right overload

```python
# Standalone: vehicle owns a new system. Use when the vehicle is the whole scene.
vehicle = veh.WheeledVehicle(
    veh.GetVehicleDataFile("Polaris/Polaris.json"),
    chrono.ChContactMethod_SMC,
)

# Shared system: required for scenes with pre-existing sysMBS bodies such as
# tanks, platforms, floating plates, ramps, or props.
vehicle = veh.WheeledVehicle(
    sysMBS,
    veh.GetVehicleDataFile("Polaris/Polaris.json"),
)
```

Valid overloads:
- `WheeledVehicle(str)`
- `WheeledVehicle(str, ChContactMethod[, bool, bool])`
- `WheeledVehicle(ChSystem*, str[, bool, bool])`

There is no `WheeledVehicle(ChSystem*, str, ChContactMethod)` overload. If
SWIG rejects that call, drop the contact-method argument, **NOT** `sysMBS`.

## Full Polaris JSON setup

```python
vehicle = veh.WheeledVehicle(
    veh.GetVehicleDataFile("Polaris/Polaris.json"),
    chrono.ChContactMethod_SMC,
)
vehicle.Initialize(chrono.ChCoordsysd(init_pos, chrono.QUNIT))

engine = veh.ReadEngineJSON(
    veh.GetVehicleDataFile("Polaris/Polaris_EngineSimpleMap.json")
)
transmission = veh.ReadTransmissionJSON(
    veh.GetVehicleDataFile("Polaris/Polaris_AutomaticTransmissionSimpleMap.json")
)
powertrain = veh.ChPowertrainAssembly(engine, transmission)
vehicle.InitializePowertrain(powertrain)

tire_json = "Polaris/Polaris_TMeasyTire.json"
for axle in vehicle.GetAxles():
    for wheel in axle.GetWheels():
        tire = veh.ReadTireJSON(veh.GetVehicleDataFile(tire_json))
        vehicle.InitializeTire(tire, wheel, chrono.VisualizationType_MESH)
```

Polaris files normally used here:
- `Polaris/Polaris.json`
- `Polaris/Polaris_EngineSimpleMap.json`
- `Polaris/Polaris_AutomaticTransmissionSimpleMap.json`
- `Polaris/Polaris_RigidTire.json`
- `Polaris/Polaris_RigidMeshTire.json`
- `Polaris/Polaris_TMeasyTire.json`
- `Polaris/Polaris_Pac02Tire.json`

Do not invent `Polaris_Engine.json`.

## HMMWV via JSON — and the mesh-tire visualization gotcha

The same `veh.WheeledVehicle(json, ChContactMethod_SMC)` + `ReadEngineJSON` /
`ReadTransmissionJSON` / `InitializeTire` structure drives the HMMWV from JSON.
When converting an existing JSON-vehicle scene, do **NOT** switch to the
`veh.HMMWV_Full` convenience wrapper — it inverts the init order and owns its own
`ChSystem`. HMMWV JSON files (note the `vehicle/` subdir, unlike Polaris's
top-level json):

- `hmmwv/vehicle/HMMWV_Vehicle.json`
- `hmmwv/powertrain/HMMWV_EngineSimpleMap.json`
- `hmmwv/powertrain/HMMWV_AutomaticTransmissionSimpleMap.json`
- `hmmwv/tire/HMMWV_RigidMeshTire.json`   (NOT plain `HMMWV_RigidTire.json` — see below)

HMMWV vs Polaris numbers: mass 2573 kg (~4×), tire radius 0.467 (vs 0.330),
wheelbase 3.38, track 1.82 — rederive the init height accordingly.

**"NO TIRE" gotcha (load-bearing):** the plain `HMMWV_RigidTire.json` visualizes
the tire as a primitive CYLINDER. Any mesh-shape extraction pass (e.g. a Blender
replay pipeline that only grabs `ChVisualShapeModelFile` +
`ChVisualShapeTriangleMesh` shapes) does NOT capture primitive shapes — only the
rim mesh (~0.48 m) survives, and the rendered vehicle appears to ride on tiny
hubs. Fix: use **`HMMWV_RigidMeshTire.json`** (viz = `hmmwv_tire_fine.obj`, a real
0.935 m tire MESH), so each spindle exposes 2 shapes `[rim, tire]` and a
per-shape-index material split (shape 0 → rim/metal, shape 1 → tire/black)
assigns correctly. Same rigid contact regime; sim behavior unchanged. Diagnose
any vehicle swap by dumping the extracted per-body shape list and each extracted
mesh's bbox dims. Worked example: `history/humvee_river_fording/iteration_001/`.

# Chassis init height

`vehicle.Initialize(ChCoordsysd(init_pos, q))` takes the chassis-frame
origin in world coordinates. To rest wheel bottoms on a flat support:

```
chassis_init_z = support_top_z + suspension_ref_height
```

`suspension_ref_height` (the chassis-origin height above the wheel-bottom
contact plane at rest) is vehicle-specific. Set it from the vehicle's known
geometry (e.g. HMMWV ~ 0.5 m, Polaris ~ 0.4 m; confirm by introspecting the
shipped JSON or by reading the spindle Z after `Initialize`), then derive Z inline.
Polaris, measured on the conda 9.0.1 build (not re-measured on 10.0; the geometry
comes from the shipped JSON, so expected unchanged): after `Initialize` at
`z = h` the spindles sit at `h + 0.40` and the tire bottoms at `h + 0.067`
(tire r = 0.330), so `init_h = 0.10` gives a gentle ~17 cm drop into settle.
If the vehicle must CRASH into props, the JSON chassis also needs an explicit
contact box — it ships none, and chassis↔tire pairs are NOT family-excluded, so
an oversized box grips all four spinning tires and the vehicle wrecks itself at
spawn (verified: skates sideways in settle, then flips at launch). **Budget for the
STEERED tire's inner-corner reach, not just the straight-ahead inner face**
(ros_city_drive iter_007, Sedan JSON): at lock the front tire's inner corner swings
inboard by ~sin(steer)·r — Sedan straight-ahead inner face |y| 0.6275 but steered
reach |y| ≈ 0.49, so a box half-width 0.57 that "clears the tires" wedges the car at
the FIRST CORNER (speed pins near 0 mid-turn, no crash). Recipe: a NARROW mid-body
box (half-width < steered reach − margin) + full-width bumper boxes placed beyond
the axle x-zones for wide frontal strikes.
**Better (ros_city_drive iter_010): CoACD hulls of the body mesh + collision-family
filtering.** Decompose the body OBJ (coacd threshold 0.05, ≤48 hulls → E90 gave 20),
bake the body's visual attach transform into the hull points, add one
`ChCollisionShapeConvexHull` per hull on the chassis. The hulls include the wheel
arches and mirrors, so filter: `chassis.GetCollisionModel().SetFamily(13)` +
`SetFamilyMask(0x7FFF & ~(1 << 12))` (mask is a SIGNED SHORT — 0xFFFF overflows),
and `SetFamily(12)` on each spindle's model, then `BindAll()`. Contact then lands
exactly at the visible body surfaces (verified: pole at door line struck, at mirror
width struck, 13 cm outside missed; full-lock circles unaffected). NB: never
`SetPos`-teleport just the chassis of an articulated vehicle mid-test — the
un-teleported spindles explode the suspension (NaN); restart or drive it there. Polaris-safe:
`ChCollisionShapeBox(mat, 2.0, 0.9, 0.6)` at `ChFramed(ChVector3d(-1.35, 0, 0.55))`
(tire inner faces at |y| = 0.510; front tire x ∈ [-0.33, 0.33], rear x ∈
[-3.05, -2.39] in chassis frame), then `system.GetCollisionSystem().BindAll()` once:

```python
SUSPENSION_REF_HEIGHT = 0.5          # chassis origin above wheel-bottom at rest
init_z = support_top_z + SUSPENSION_REF_HEIGHT
init_pos = chrono.ChVector3d(planner_x, planner_y, init_z)
```

X/Y come from the planner's `scene_predicates[]`; only Z is derived here, because
the planner doesn't know per-vehicle suspension geometry. The asserts below
validate the actual wheel-bottom Z after `Initialize` and tell you how far to nudge it.

# Assert footprint after Initialize()

The chassis-frame origin is **NOT** the geometric center for every
vehicle. Polaris puts the front axle at `x=0` and the rear axle at
`x=-2.7153` in chassis frame, so calling
`polaris.Initialize(ChCoordsysd(ChVector3d(-4, 0, z)))` lands the front
axle at world `x=-4` and the rear axle at `x=-6.72`. HMMWV / Sedan put the
chassis origin at the geometric center, so the same shift convention does not
generalize. Assert the world-frame footprint inline immediately after
`Initialize(...)`, reading the actual spindle world positions off the vehicle.

`vehicle.GetVehicle().GetSpindlePos(axle, side)` returns the world-frame
spindle center after `Initialize`. The wheel bottom is that Z minus the
tire radius. Assert it sits on the support:

```python
TIRE_RADIUS = 0.33          # from the tire JSON / wheel geometry
ZTOL = 0.05                 # allowed wheel-bottom overlap/clearance vs support top

veh_obj = vehicle.GetVehicle()
spindle_world = []
for axle in range(veh_obj.GetNumberAxles()):
    for side in (veh.LEFT, veh.RIGHT):
        p = veh_obj.GetSpindlePos(axle, side)
        spindle_world.append(p)

wheel_bottom_z = min(p.z for p in spindle_world) - TIRE_RADIUS
assert wheel_bottom_z >= PLT_TOP_Z - ZTOL, (
    f"vehicle sinks into support: wheel bottom z={wheel_bottom_z:.3f} "
    f"vs support top z={PLT_TOP_Z:.3f}; raise SUSPENSION_REF_HEIGHT by "
    f"{PLT_TOP_Z - wheel_bottom_z:.3f} m"
)

# Bounded platform only: every spindle must land inside the footprint.
for p in spindle_world:
    assert LEFT_PLT_X - PLT_X / 2 <= p.x <= LEFT_PLT_X + PLT_X / 2, (
        f"spindle x={p.x:.3f} off platform — vehicle origin convention shift; "
        f"adjust VEH_INIT_X (Polaris origin = front axle, not center)"
    )
    assert LEFT_PLT_Y - PLT_Y / 2 <= p.y <= LEFT_PLT_Y + PLT_Y / 2
```

Read spindle positions, not `body.GetTotalAABB()`, which returns ±DBL_MAX
for any body without a registered collision shape (the default
state of the chassis and spindles immediately after `Initialize(...)`).

If the support is SCM terrain or RigidTerrain (no flat-platform bounds),
drop the X/Y footprint asserts and keep only the wheel-bottom-z assert
against `terrain.GetHeight(...)` at the spawn point.

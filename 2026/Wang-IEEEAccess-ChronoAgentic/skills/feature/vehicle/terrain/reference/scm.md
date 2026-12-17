# SCM Terrain — full construction

Part of the terrain skill — read when building deformable SCM (Bekker-Wong soft-soil) terrain: soil params, moving patch, tire collision cylinders, support plane, sinkage plot, heightmap.

`SCMTerrain` is a deformable soft-soil model suitable for off-road driving: wheels sink into the surface and leave visible ruts.

## Prerequisites

CRITICAL: The ChSystem MUST have a collision system BEFORE constructing `SCMTerrain`.
SCMTerrain's constructor checks for an associated collision system and raises `RuntimeError` if none is found.

If you are creating the system yourself (not via a vehicle wrapper):
```python
sys.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
# MUST be called BEFORE constructing SCMTerrain
```

If using a vehicle wrapper (`hmmwv.Initialize()` etc.), the ground-truth order is
exactly:

```python
vehicle.Initialize()
vehicle.GetSystem().SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
terrain = veh.SCMTerrain(vehicle.GetSystem())
```

This one post-`Initialize()` `SetCollisionSystemType(Type_BULLET)` call is
sanctioned and required before building `SCMTerrain`; every SCM truth script
does it. The "do not call `SetCollisionSystemType` after Initialize" warning in
Pitfalls is narrower than it reads: it warns against re-creating an
already-built collision system (calling it a second time, or switching type),
which orphans the bodies' collision `impl` pointers. Setting the type once to
`Type_BULLET` right after `Initialize()` and before any SCM/terrain collision
work is the correct, truth-matching pattern. (Collision-system basics: see
`skills/baseline/system/SKILL.md`.)

## Construction

```python
terrain = veh.SCMTerrain(system)   # takes the vehicle's ChSystem
```

## Soil Parameters (All 8 Are Required)

Signature: `SetSoilParameters(Bekker_Kphi, Bekker_Kc, Bekker_n, Mohr_cohesion, Mohr_friction, Janosi_shear, elastic_K, damping_R)`

```python
terrain.SetSoilParameters(
    2e6,    # Bekker_Kphi    — frictional modulus (Pa)
    0,      # Bekker_Kc      — cohesive modulus
    1.1,    # Bekker_n       — exponent (1.0 soft → 1.5 hard)
    0,      # Mohr_cohesion  — cohesive limit (Pa)
    30,     # Mohr_friction  — friction angle (deg)
    0.01,   # Janosi_shear   — shear coefficient (m)
    2e8,    # elastic_K      — elastic stiffness (Pa/m)
    3e4,    # damping_R      — vertical damping (Pa·s/m)
)
```

Exactly 8 positional args are required, no keyword form. Do not omit `damping_R` (8th arg) and do not add a 9th.

## Moving Patch (MANDATORY for Large Patches)

SCM does a ray-cast per grid vertex per step. A 120×120 m patch at 5 cm resolution is ~6 million vertices and will grind the sim. Attach a moving patch so only cells near the vehicle are updated. The 10.0 API name is `AddActiveDomain(body, OOBB_center, OOBB_dims)`; `AddMovingPatch` is gone. (9.0.0: `AddMovingPatch`, same signature — the name the 9.0.0-era SCM truth scripts use; see `skills/baseline/pipeline/reference/pychrono_10_deltas.md`.)

CRITICAL: Attach the moving patch to the CHASSIS body, **NOT** to wheel spindles.

SCM projects the OOBB using the reference body's orientation. Wheel spindles rotate at hundreds of RPM, so the OOBB rotates with them, causing the projected terrain range to become empty at many rotation angles. Result: `rays=0`, zero deformation, no ruts.

```python
# CORRECT — chassis body stays level, stable OOBB projection
terrain.AddActiveDomain(
    vehicle.GetChassisBody(),
    chrono.ChVector3d(0, 0, 0),     # local OOBB centre offset
    chrono.ChVector3d(5, 3, 1),     # OOBB dimensions (m) — truth uses (5, 3, 1)
)
```

```python
# WRONG — spindle rotates, OOBB becomes degenerate → rays=0
for axle in hmmwv.GetVehicle().GetAxles():
    terrain.AddActiveDomain(
        axle.m_wheels[0].GetSpindle(),   # DO NOT USE
        chrono.ChVector3d(0, 0, 0),
        chrono.ChVector3d(1.5, 1.0, 1.5),
    )
```

## Initialize

```python
terrain.Initialize(120.0, 120.0, 0.1)
# length (m), width (m), grid resolution (m).
# 0.1 m grid is a good balance for performance with visible ruts.
# 0.05 m gives finer ruts but 4× more vertices and ray-cast cost.
```

## Texture

```python
terrain.SetMeshWireframe(False)
terrain.SetTexture(
    chrono.GetChronoDataFile("vehicle/terrain/textures/dirt.jpg"),
    80, 80,  # UV tiling
)
```

## Tire Collision Cylinders (REQUIRED for Non-Rigid Tires)

SCM detects tire contact via `ChCollisionSystem::RayHit()`: it casts rays from each grid vertex and looks for collision shapes. **RIGID** tires add their own collision geometry automatically. TMEASY / PAC02 / FIALA tires do **NOT**; you must add explicit collision cylinders to each spindle.

```python
tire_rad = hmmwv.GetVehicle().GetAxles()[0].m_wheels[0].GetTire().GetRadius()
tire_w = hmmwv.GetVehicle().GetAxles()[0].m_wheels[0].GetTire().GetWidth()
tire_mat = chrono.ChContactMaterialSMC()
tire_mat.SetFriction(0.9)
tire_mat.SetRestitution(0.1)

TIRE_FAMILY = 1
SUPPORT_FAMILY = 4

for axle in hmmwv.GetVehicle().GetAxles():
    for iw in range(2):
        spindle = axle.m_wheels[iw].GetSpindle()
        spindle.AddCollisionShape(
            chrono.ChCollisionShapeCylinder(tire_mat, tire_rad + 0.04, tire_w),
            chrono.ChFramed(chrono.VNULL, chrono.QuatFromAngleX(math.pi / 2)),
        )
        spindle.EnableCollision(True)
        sp_cm = spindle.GetCollisionModel()
        sp_cm.SetFamily(TIRE_FAMILY)
        sp_cm.DisallowCollisionsWith(TIRE_FAMILY)
        sp_cm.DisallowCollisionsWith(SUPPORT_FAMILY)

# MANDATORY: rebuild all collision models after post-init shape changes
system.GetCollisionSystem().BindAll()
```

Three critical rules for tire collision cylinders:

Rule 1: Use `tire_rad + 0.04` not `tire_rad`. The extra 4 cm ensures the collision cylinder extends slightly below the terrain surface at the TMEASY equilibrium spindle height, guaranteeing SCM detects sinkage.

Rule 2: NEVER call `DisallowCollisionsWith(0)` (family 0). Bullet's `RayHit()` queries use family 0 by default. If you disallow family 0 on the tire cylinder, SCM's ray-casts are filtered out, giving `hits=0` and no ruts form. Chassis-tire non-collision should be handled on the chassis side, not on the tire side.

Rule 3: Call `collsys.BindAll()` after adding shapes. The per-model `Remove()`/`BindItem()` path does **NOT** work; `BindItem()` checks `HasImplementation()` and silently skips models that are already bound. `BindAll()` forces Bullet to rebuild all collision models, making the new cylinders visible to ray-casts.

## Support Plane for Dynamic Props (Optional)

SCM is a depth-based deformable surface, not a general rigid ground. Dynamic props (rocks, cottage) placed on the terrain will free-fall through z=0. Add a hidden rigid support plane:

```python
# Inline contact material (no helper). SMC system -> ChContactMaterialSMC.
support_mat = chrono.ChContactMaterialSMC()
support_mat.SetFriction(0.9)
support_mat.SetRestitution(0.01)
support_mat.SetYoungModulus(2e7)
support = chrono.ChBodyEasyBox(120.0, 120.0, 0.2, 1000, False, True, support_mat)
support.SetName("asset_support_ground")
support.SetPos(chrono.ChVector3d(0, 0, -0.1))  # top at z=0 (SCM rest plane)
support.SetFixed(True)
support.EnableCollision(True)

support_cm = support.GetCollisionModel()
support_cm.SetFamily(SUPPORT_FAMILY)
support_cm.DisallowCollisionsWith(TIRE_FAMILY)       # tires ride on SCM, not support
support_cm.DisallowCollisionsWith(CHASSIS_FAMILY)    # chassis rides on SCM
support_cm.DisallowCollisionsWith(3)                 # chassis sub-body family
system.AddBody(support)
```

## Sinkage Visualization

`SetPlotType` (the sinkage/pressure heatmap) is legacy-window-only; the headless sensor cam shows plain geometric mesh deformation, which is the expected and correct look.

## Heightmap Variant (bumps / hills / pools)

Truth (scm_hill) initializes SCM from a shipped bump heightmap via the vehicle
data-file helper (10.0: `veh.GetVehicleDataFile`; the 9.0.0-era truth spells it
`veh.GetDataFile`):

```python
terrain.Initialize(veh.GetVehicleDataFile("terrain/height_maps/bump64.bmp"),
                   40, 40, -1, 1, 0.02)
# signature: Initialize(heightmap_file, length, width, hMin, hMax, resolution)
terrain.SetTexture(veh.GetVehicleDataFile("terrain/textures/dirt.jpg"), 6.0, 6.0)
```

For a pool/depression, map the height range to negative depth instead, e.g.
`Initialize(heightmap_path, scm_size, scm_size, -pool_depth, 0.0, scm_resolution)`
(16-bit image, white=hMax, black=hMin).

## HMMWV on SCM needs a non-rigid tire

The `HMMWV_Full` default tire is **RIGID** and will not drive on **SCM** at any throttle.
Truth sets `vehicle.SetTireType(veh.TireModelType_TMEASY)` (+ `SetTireStepSize(...)`)
before `Initialize()`. See `skills/feature/vehicle/wheeled_vehicle/SKILL.md` and the Pitfalls table.

## Simulation Loop

SCM uses the standard terrain synchronize/advance pattern:

```python
terrain.Synchronize(time)
terrain.Advance(step_size)
# Pass terrain into vehicle.Synchronize so the wheels sample it
hmmwv.Synchronize(time, driver_inputs, terrain)
```

---
name: terrain
description: >-
  Create the terrain surface under a wheeled vehicle or rover. Use RigidTerrain
  (flat/heightmap rigid body, Bullet contacts) for paved/flat/fast scenes, or
  SCMTerrain (Bekker-Wong deformable soft soil) for off-road ruts/sinkage, or
  CRMTerrain (PyChrono FSI/SPH continuum) for flowing media / wading — see
  reference/crm.md. Triggers: RigidTerrain, SCMTerrain, CRMTerrain, heightmap
  terrain, soil parameters, off-road / deformable / soft-soil driving, mud or
  water wading, vehicle ground.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: veh
  tier: feature
  set: skills
---

# Skill: Vehicle Terrain

Code style is governed by `skills/baseline/code_style/SKILL.md`; the canonical
codegen contract for this set is `skills/baseline/code_style/reference/codegen_contract.md`.

## Fast path

Most vehicle demos want a flat rigid patch — start here:

```python
terrain = veh.RigidTerrain(veh_obj.GetSystem())

# NSC material
patch_mat = chrono.ChContactMaterialNSC()
patch_mat.SetFriction(0.9)
patch_mat.SetRestitution(0.01)

# SMC material
patch_mat = chrono.ChContactMaterialSMC()
patch_mat.SetFriction(0.9)
patch_mat.SetRestitution(0.01)
patch_mat.SetYoungModulus(2e7)

# Add patch (flat ground). AddPatch overloads:
#   flat:      AddPatch(mat, ChCoordsysd, length, width)
#   mesh:      AddPatch(mat, ChCoordsysd, mesh_file)
#   heightmap: AddPatch(mat, ChCoordsysd, bmp_file, length, width, hMin, hMax)
patch = terrain.AddPatch(
    patch_mat,
    chrono.CSYSNORM,  # centered at origin, no rotation
    terrainLength,    # X direction size
    terrainWidth      # Y direction size
)

# Visual
patch.SetTexture(veh.GetVehicleDataFile("terrain/textures/tile4.jpg"), 200, 200)
patch.SetColor(chrono.ChColor(0.8, 0.8, 0.5))

terrain.Initialize()
```

Rigid terrain parameters:
- Friction: 0.8 - 0.9 (friction coefficient)
- Restitution: 0.01 (bounciness)
- YoungModulus: 2e7 (SMC only, stiffness)

Canonical per-demo defaults (rigid_highway/rigid_multipatches/scm/scm_hill): see reference/canonical.md.

**Flat city/lot scenes: paint road/lane graphics onto the PATCH BODY (ros_city_drive
iter_001).** A uniform-texture patch reads as an "open plaza" to the VLM even when the
plan defines a road grid on it. Make roads visible with dark `ChVisualShapeBox` ribbons
added as visual shapes on `patch.GetGroundBody()` (top ~1 cm above the surface — OptiX
is ray-traced, no z-fighting). Do NOT put them on a separate visual-only decor body:
the OptiX sensor renderer skips bodies without collision geometry, so they'd be
invisible in the render.

## Core rules

### SCM vs Rigid: picking one

- RigidTerrain (`veh.RigidTerrain`): flat / heightmap rigid body, Bullet contacts. Low cost. Use for fast demos, paved roads, baseline sanity. **Default** for paved/flat scenes.
- SCMTerrain (`veh.SCMTerrain`): Bekker-Wong empirical soft soil, deformable grid. Medium cost. Use for off-road ruts, sinkage, deformation.
- CRMTerrain (`veh.CRMTerrain`): SPH continuum granular soil (or CFD water) fully coupled to the vehicle. High cost (GPU SPH). Use when the media must FLOW — deep deformable soil pits, plowed/churned material, water wading. Hard constraints: one SPH system per process, `terrain.Advance` owns the vehicle step. Read `reference/crm.md` before building.
- Off-road HMMWV / military / agricultural → SCM. Flat paved road, fast demo → RigidTerrain. Flowing media / wading → CRM.
- If unsure, RigidTerrain is the default.

Terrain is required for any wheeled vehicle simulation. For full SCM construction
(soil params, moving patch, tire collision cylinders, support plane, sinkage plot,
heightmap), read `reference/scm.md`.

### SCM pitfalls summary (read before building SCM)

- **Collision system FIRST**: the ChSystem MUST have a Bullet collision system
  *before* constructing `SCMTerrain`, or the constructor raises `RuntimeError`.
  With a vehicle wrapper, the one sanctioned post-`Initialize()` call is
  `vehicle.GetSystem().SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)`
  right before building the terrain. Do NOT call it a second time / switch type.
  (Collision-system basics: `skills/baseline/system/SKILL.md`.)
- **HMMWV on SCM needs a non-rigid tire**: the `HMMWV_Full` default tire is
  **RIGID** and will not drive on **SCM** at any throttle. Set
  `vehicle.SetTireType(veh.TireModelType_TMEASY)` (+ `SetTireStepSize(...)`)
  before `Initialize()`. See `skills/feature/vehicle/wheeled_vehicle/SKILL.md`.
- **Moving patch on the CHASSIS, not spindles** — a rotating spindle OOBB goes
  degenerate → `rays=0`, no ruts.
- **Non-rigid tires need explicit collision cylinders** on each spindle (radius
  `tire_rad + 0.04`), then `system.GetCollisionSystem().BindAll()`. Never
  `DisallowCollisionsWith(0)`.
- **Props need a hidden rigid support plane** (SCM is depth-based, props fall
  through z=0).

Full detail and verbatim code for each of these is in `reference/scm.md`.

### SCM troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Chassis doesn't translate at any throttle, `GetSpeed()` oscillates around 0 | `TireModelType_RIGID` (the `HMMWV_Full` default) on SCM — no slip/grip curve, wheels break loose under engine torque | `SetTireType(TireModelType_TMEASY)` + `SetTireStepSize(step)` + add spindle cylinders (next row). Do not try to rescue with stiffer soil / higher cohesion — the failure is structural. See `skills/feature/vehicle/wheeled_vehicle/SKILL.md`. |
| `rays=0` | Moving patch on rotating spindle | Use chassis body for `AddActiveDomain` |
| `hits=0` (rays > 0) | `DisallowCollisionsWith(0)` on tire | Remove that call; handle on chassis side |
| `hits=0` (rays > 0) | Missing `BindAll()` after shape changes | Call `collsys.BindAll()` after adding tire cylinders |
| `patches=0` (hits > 0) | Collision cylinder too small | Use `tire_rad + 0.04` not `tire_rad` |
| No ruts with TMEASY | No tire collision cylinders | Add explicit `ChCollisionShapeCylinder` to each spindle |
| Want "colored" C++-style ruts (sinkage heatmap) | `SetPlotType` not called | Legacy-window-only: `terrain.SetPlotType(...)` before `Initialize()` gives the sinkage heatmap under Irrlicht; the headless sensor cam shows plain geometric mesh deformation (which is fine). |
| Props fall through z=0 | No rigid support plane | Add hidden `ChBodyEasyBox` at z=-0.1 |
| Do NOT *re-create* the collision system after `hmmwv.Initialize()` | A SECOND `SetCollisionSystemType()` (or switching type) creates a new collision system, leaving dangling `impl` pointers on all HMMWV bodies — `BindAll()` skips them | The single sanctioned post-Initialize call is `SetCollisionSystemType(Type_BULLET)` right before building `SCMTerrain` (truth does this); do not call it again afterward — only `BindAll()` for later shape edits |

### Sampled-road (CRG) terrain — road ribbon + heightfield grass  → `reference/crg_heightfield_terrain.md`

Building a "tarmac ribbon on grass" scene from a CRG `.crg` (or any road-mesh + surrounding-terrain
pair)? **Read `reference/crg_heightfield_terrain.md` — it is the full recipe.** Four load-bearing
rules, each learned from a shipped bug:

1. **ONE collision surface.** The road is the *only* `RigidTerrain.AddPatch`; the grass is a
   **visual-only `chrono.ChBody()`** (no `ChCollisionModel`). Two rigid sheets within a tire radius
   pinch the tire and lock the car at ~0.6 m/s (`GetNumContacts()==0` is normal — TMEASY reads the
   height field, not a Bullet contact).
2. **Grass = a single-valued HEIGHTFIELD `z=f(x,y)`, not a swept apron.** A wide apron swept along a
   compact self-folding circuit is multi-valued (sections' aprons pile up across the infield) and
   renders as **floating grass slabs / tan mounds / z-fight bands**; a lower-envelope trim only
   *reduces* it. `crg_demo/make_terrain_heightfield.py` (nearest-road-z grid, gaussian-smoothed,
   sunk ~0.08 m) cannot self-overlap by construction. Don't iterate on trimming — switch to this.
   **Spread-out / long track** (6 km loop, point-to-point): add the `band` mask so the grass is only a
   ribbon around the road, not a full-bbox field that invents flat plateaus in the far infield.
3. **Foot props on the SAME heightfield the camera sees** (`ground_z_fn` reads the visual mesh), or
   trees float / ground clips their trunks.
4. **Paint road markings ONTO the road surface, not the centreline z.** Edge/lane lines at the centreline
   z with a yaw-only box float above the low shoulder / sink into the high one (camber) and don't lie flat
   on a grade. Sample the **road-mesh z at each edge point** and orient each segment to the **road-surface
   normal** (`ChMatrix33d.SetFromDirectionAxes(T,B,N)`).

Also: keep the car on the tarmac with **curvature-adaptive speed** (road-only collision means an
off-road excursion falls through — `vehicle/driver/reference/path_follower.md`); **recenter**
far-from-origin tracks and **bake mesh-prop scale** for OptiX (memories
`crg-racetrack-terrain-single-surface`, `opencrg-no-python-binding`).

## Allowed API (concise)

- `veh.RigidTerrain(system)` → `AddPatch(mat, csys, length, width)` → `Initialize()`; patch `SetTexture` / `SetColor`.
- `veh.SCMTerrain(system)` → `SetSoilParameters(...)` (8 args) → `AddActiveDomain(chassis, ctr, dims)` (9.0.0: `AddMovingPatch`) → `Initialize(length, width, res)` or `Initialize(bmp, l, w, hMin, hMax, res)`; `SetTexture`, `SetMeshWireframe`, `SetPlotType`, `Synchronize`/`Advance`.
- Materials: `chrono.ChContactMaterialNSC()` / `ChContactMaterialSMC()` with `SetFriction` / `SetRestitution` / `SetYoungModulus`.
- Tire cylinders: `chrono.ChCollisionShapeCylinder(mat, r, w)` + spindle `AddCollisionShape` / `EnableCollision` / `GetCollisionModel` + family rules; `system.GetCollisionSystem().BindAll()`.

Full contract: `reference/api.md`.

## Skill Dependencies

For vehicle setup and system creation:
- `skills/baseline/system/SKILL.md`: ChSystem creation
- `skills/feature/contact/SKILL.md`: Contact materials
- `skills/feature/vehicle/wheeled_vehicle/SKILL.md`: Vehicle creation
- `skills/feature/vehicle/driver/SKILL.md`: Driver systems

## Reference

- `reference/scm.md` — full SCM construction: prerequisites, 8 soil params, moving patch (correct + wrong), Initialize, texture, tire collision cylinders (3 rules), support plane, sinkage visualization, heightmap variant, TMEASY tire note, sim loop.
- `reference/crm.md` — CRM (SPH continuum) terrain: construction + canonical loop (`terrain.Advance` owns the vehicle step — never call `vehicle.Advance`), computational domain spanning the whole route, one-SPH-system-per-process limit, box-side open/closed strategy, water-wading stability params, feasible/not-feasible matrix, spawn margins, NaN retry discipline.
- `reference/api.md` — full API contract (allowed classes / methods / constants).

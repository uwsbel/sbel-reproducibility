# CRM Terrain — vehicle on SPH continuum soil

Part of the terrain skill — read when coupling a wheeled vehicle to SPH continuum terrain via `veh.CRMTerrain`: construction, FSI wheels, the canonical loop, computational domain, box-side strategy, the one-SPH-system limit, water wading, feasibility matrix, spawn margins, retry discipline.

`CRMTerrain` is a `ChFsiProblemCartesian` subclass that is also a `ChTerrain`: it couples an SPH continuum (granular soil via `SetElasticSPH`, or CFD water via `SetCfdSPH`) to a built-in vehicle. Verified working in PyChrono 9.0.1; expected-good on 10.0 — the CRM/FSI API is unchanged 9→10 and the `pychrono10` FSI/CRM smoke test passes, but this full recipe is not re-verified there (see `skills/baseline/pipeline/reference/pychrono_10_deltas.md`). Canonical demo, fetched through `/rag`: `demo_VEH_CRMTerrain_WheeledVehicle.py` (Polaris on CRM soil).

## Construction

Vehicle first (JSON-spec Polaris, SMC), then solver settings, then the terrain:

```python
import pychrono.fsi as fsi

vehicle = veh.WheeledVehicle(veh.GetVehicleDataFile("Polaris/Polaris.json"),
                             chrono.ChContactMethod_SMC)
vehicle.Initialize(chrono.ChCoordsysd(chrono.ChVector3d(start_x, 0, init_h), chrono.QUNIT))
engine = veh.ReadEngineJSON(veh.GetVehicleDataFile("Polaris/Polaris_EngineSimpleMap.json"))
trans = veh.ReadTransmissionJSON(
    veh.GetVehicleDataFile("Polaris/Polaris_AutomaticTransmissionSimpleMap.json"))
vehicle.InitializePowertrain(veh.ChPowertrainAssembly(engine, trans))
for axle in vehicle.GetAxles():
    for wheel in axle.GetWheels():
        tire = veh.ReadTireJSON(veh.GetVehicleDataFile("Polaris/Polaris_RigidTire.json"))
        vehicle.InitializeTire(tire, wheel, chrono.VisualizationType_MESH)

sysMBS = vehicle.GetSystem()
sysMBS.SetSolverType(chrono.ChSolver.Type_BARZILAIBORWEIN)
sysMBS.SetTimestepperType(chrono.ChTimestepper.Type_EULER_IMPLICIT_LINEARIZED)
sysMBS.SetNumThreads(8, 1, 6)
sysMBS.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)

step = 5e-4                                # 5e-4 granular; 2.5e-4 water (see Wading below)
terrain = veh.CRMTerrain(sysMBS, spacing)  # spacing 0.04-0.05 granular (0.08 also fine); 0.06 water
terrain.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, -9.81))
terrain.SetStepSizeCFD(step)
terrain.RegisterVehicle(vehicle)           # installs the MBD callback — see Simulation Loop
```

## Granular Soil (SetElasticSPH)

```python
mp = fsi.ElasticMaterialProperties()
mp.density = 1700
mp.Young_modulus = 1e6
mp.Poisson_ratio = 0.3
mp.mu_I0 = 0.04
mp.mu_fric_s = 0.8
mp.mu_fric_2 = 0.8
mp.average_diam = 0.005
mp.cohesion_coeff = 5e3
terrain.SetElasticSPH(mp)

sp = fsi.SPHParameters()
sp.integration_scheme = fsi.IntegrationScheme_RK2
sp.initial_spacing = spacing
sp.d0_multiplier = 1.2
sp.free_surface_threshold = 0.8   # 10.0 name; `kernel_threshold` does NOT exist (AttributeError)
sp.artificial_viscosity = 0.5
sp.shifting_method = fsi.ShiftingMethod_PPST
sp.shifting_ppst_push = 3.0
sp.shifting_ppst_pull = 1.0
sp.viscosity_method = fsi.ViscosityMethod_ARTIFICIAL_BILATERAL
sp.boundary_method = fsi.BoundaryMethod_ADAMI
terrain.SetSPHParameters(sp)
```

Cohesion is the traction knob: `cohesion_coeff 1.5e3` (softer) lets a Polaris climb out of a soil pit; `4e3` bogs it.

## FSI Wheels

Register each spindle as a rigid FSI body carrying the tire collision mesh:

```python
wheel_geom = chrono.ChBodyGeometry()
wheel_geom.coll_meshes.append(chrono.TrimeshShape(
    chrono.VNULL, chrono.QUNIT,
    veh.GetVehicleDataFile("Polaris/meshes/Polaris_tire_collision.obj"), chrono.VNULL))
for axle in vehicle.GetAxles():
    for wheel in axle.GetWheels():
        terrain.AddRigidBody(wheel.GetSpindle(), wheel_geom, False)
```

## Active Domain, Construct, Initialize

```python
terrain.SetActiveDomain(chrono.ChVector3d(0.8))  # moving patch: only SPH near the vehicle active
terrain.SetActiveDomainDelay(0.0)

sides = fsi.BoxSide_Z_NEG | fsi.BoxSide_Y_NEG | fsi.BoxSide_Y_POS   # see Box Sides below
terrain.Construct(chrono.ChVector3d(L, W, depth),
                  chrono.ChVector3d(cx, cy, bottom_z),  # pos.z is the BOTTOM of the SPH box
                  sides)
terrain.SetComputationalDomain(...)   # see next section — MUST be called BEFORE Initialize
terrain.Initialize()
aabb = terrain.GetSPHBoundingBox()
```

`Construct` pos.z is the **BOTTOM** of the SPH box:

- CRM soil with its top flush with a road at z=0 → `bottom_z = -depth`; drive on `aabb.max.z` (soil top).
- Water sitting on a rigid riverbed at z=0 → `bottom_z = 0` (water spans 0..depth); the driving surface is `aabb.min.z` (the bed).

A `RigidTerrain` bed/road on the same `sysMBS` coexists fine with the one SPH system (rigid ≠ SPH): the wheels ride the rigid surface via Bullet while the SPH couples through the wheels' BCE markers. `vehicle.Synchronize(t, driver_inputs, terrain)` with `terrain = CRMTerrain` works while the wheels also roll on a separate `RigidTerrain` patch — a rigid approach + one SPH patch under one vehicle is fine.

## Computational Domain Must Span the WHOLE Route

The hash-grid (computational) domain must enclose the vehicle's wheel BCE markers along the **entire** route — not just the SPH patch. A vehicle starting on a rigid approach far from the patch has its wheel markers outside the patch's auto domain → `calcHashD ... out of min boundary` SIGABRT.

```python
terrain.SetComputationalDomain(
    chrono.ChAABB(chrono.ChVector3d(-4.0, -3.5, -1.5),
                  chrono.ChVector3d(23.0, 3.5, 2.5)),
    fsi.BC_NONE)   # call BEFORE terrain.Initialize()
```

Extend the domain past the end of the route (e.g. past a climb-out ramp) and brake before the domain edge — wheels leaving the hash grid at the end of a run also SIGABRT.

## Simulation Loop — VERSION-DEPENDENT (read this before writing the loop)

> **PyChrono 10.0 (verified 2026-08-26, `vehicle_crm_terrain_drive`): `terrain.Advance()` does
> NOT step the multibody system, and neither does `terrain.DoStepDynamics()`.** `RegisterVehicle`'s
> MBD callback never fires through the Python bindings on this build. The SPH side steps fine
> (marker positions change), but `sysMBS.GetChTime()` stays at **0.0** forever, the vehicle never
> moves, and a `while sysMBS.GetChTime() < time_end:` loop **spins forever** writing identical rows.
> `AttachMultibodySystem(sysMBS)` does not help. The failure is SILENT — clean exit code, no
> exception, plausible-looking log.
>
> The working 10.0 loop steps all three explicitly:
>
> ```python
> driver.Synchronize(t); terrain.Synchronize(t); vehicle.Synchronize(t, driver_inputs, terrain)
> driver.Advance(step)
> terrain.DoStepDynamics(step)   # SPH step + FSI wrench onto the wheel bodies
> vehicle.Advance(step)          # vehicle subsystems ONLY — with a shared system this does not step it
> sysMBS.DoStepDynamics(step)    # the MBD step: on 10.0 the loop owns it
> ```
>
> Diagnostic that separates the two halves in seconds — step N times, then compare
> `fluid.GetParticlePositionsNumpy()` against a saved copy AND `sysMBS.GetChTime()`:
> SPH moving + `dChTime == 0` is exactly this bug.
>
> Corollaries on 10.0:
> - **`vehicle.Advance()` is REQUIRED here, not forbidden.** The 9.0.1-era "never call
>   vehicle.Advance — it double-steps" rule below assumes a working MBD callback. With
>   `WheeledVehicle(sysMBS, json)` (the shared-system form),
>   `vehicle.Advance()` advances tires/powertrain/subsystems and does **not** touch the system
>   clock, so it cannot double-step.
> - The bundled `demo_VEH_CRMTerrain_WheeledVehicle.py` has the same defect on 10.0: it calls
>   only `terrain.Advance(step_size)` and keeps its own `time += step_size` counter, so it renders
>   a frozen vehicle rather than hanging. Do not copy its loop.

### 9.0.1 behaviour (historical — the MBD callback DID work there)

## Simulation Loop — terrain.Advance OWNS the vehicle step

`RegisterVehicle` installs an MBD callback: `terrain.Advance` → `DoStepDynamics` steps the SPH solver AND calls back `vehicle->Advance`. NEVER call `vehicle.Advance` yourself — that double-steps the vehicle.

```python
driver.Synchronize(t)
terrain.Synchronize(t)
vehicle.Synchronize(t, driver_inputs, terrain)
driver.Advance(step)
terrain.Advance(step)   # steps SPH + vehicle (MBD callback). NO vehicle.Advance!
```

## One SPH System per Process (HARD LIMIT)

Only ONE SPH system can exist per process. A second `ChFsiProblemCartesian`/`CRMTerrain` on the same `sysMBS` crashes with `calcHashD ... out of min boundary` SIGABRT — the second system's hash grid sees the first system's particles (global CUDA SPH state). See `skills/feature/fsi/SKILL.md`.

Consequences:

- Real-SPH CRM granular soil and real-SPH CFD water CANNOT coexist in one continuous sim.
- To show both with one vehicle: TWO separate runs (separate processes) stitched into one video, OR substitute SCM (Bekker-Wong, `reference/scm.md`) for the soft-soil zone so only the water is SPH.

## Box Sides — Open vs Closed

- **Drive-THROUGH** (enter and exit): open both X ends — `sides = fsi.BoxSide_Z_NEG | fsi.BoxSide_Y_NEG | fsi.BoxSide_Y_POS` (omit `X_NEG`/`X_POS`).
- **Drive-IN** (stop inside the patch): open ONLY the entry (-X) face — `sides = fsi.BoxSide_Z_NEG | fsi.BoxSide_Y_NEG | fsi.BoxSide_Y_POS | fsi.BoxSide_X_POS`. An open +X face starves the wheel BCE markers of neighbors → density NaN the instant a wheel reaches it. Brake ~4 m before the far +X wall.
- The upstream demo walls everything with `fsi.BoxSide_ALL & ~fsi.BoxSide_Z_POS` (no drive-in/out).

## Water Wading (SetCfdSPH) — Stability Recipe

For water, configure with `SetCfdSPH(fsi.FluidProperties())` instead of `SetElasticSPH`. A vehicle in CFD water with NO solid bed SINKS (the FSI wheels push water, they do not ride on it) and then NaNs. A faithful ford = a RIGID bed (`RigidTerrain`) the wheels drive on + the CFD water layer on top for splash/drag.

Regime-specific calibration for vehicle wading — the canonical dam-break/official-water SPH blocks are owned by `skills/feature/fsi/SKILL.md` (Core rules); the deltas here (`num_bce_layers` 4, `max_velocity` 12, spacing 0.06) are deliberate wading values, not drift.

```python
fp = fsi.FluidProperties()
fp.density = 1000.0
fp.viscosity = 1.0
terrain.SetCfdSPH(fp)

sp = fsi.SPHParameters()
sp.integration_scheme = fsi.IntegrationScheme_RK2
sp.num_bce_layers = 4
sp.initial_spacing = spacing            # 0.06 for water
sp.shifting_method = fsi.ShiftingMethod_XSPH
sp.shifting_xsph_eps = 0.5
sp.artificial_viscosity = 0.2           # 0.2-0.3
sp.eos_type = fsi.EosType_TAIT
sp.max_velocity = 12.0
sp.density_reinit_steps = 200
sp.use_delta_sph = True
sp.delta_sph_coefficient = 0.1
sp.viscosity_method = fsi.ViscosityMethod_ARTIFICIAL_UNILATERAL
sp.boundary_method = fsi.BoundaryMethod_ADAMI
terrain.SetSPHParameters(sp)
```

Hard-won stability rules:

- **spacing 0.06** for water (CRM granular is fine at 0.08). Finer spacing needs a SMALLER step (CFL) — going 0.08 → 0.07 at the same 2.5e-4 step crashes MORE.
- **step 2.5e-4** for water (5e-4 for granular).
- **depth ~0.20** — depth is THE stability knob. 0.20 wades cleanly (wheels only partly submerged = gentle coupling); 0.28 NaNs almost every run in a recessed pool (deeper = more violent wheel-water coupling; an open +X exit face is the weak point at depth).
- **Narrow channel** (W ≈ 2.6) — wide = more particles and less stable.
- **Straight wade** at ~2.5–3 m/s — turning in deep water NaNs faster.
- **Level entry** — descend the ramp, LEVEL OUT on ~6 m of flat rigid bed margin, THEN enter the water horizontally. Entering while still on the ramp slope = plunge = NaN.
- **Floating debris**: real FSI floating bodies (`AddRigidBodyBox`) are too fragile — dropping/colliding blocks NaN the solve. Render floating blocks as kinematic visual proxies bobbing at the surface instead.

## Feasible / Not Feasible

| Scenario | Verdict | Notes |
|----------|---------|-------|
| Flat CRM soil patch, drive-through or drive-in | WORKS | canonical pattern above |
| Ramped CRM soil pit (descend, rut, climb out) | WORKS | keep soil top at z=0, OPEN both X faces; raise the surrounding rigid ground (RH ≈ 0.30) with rigid ramps down to the soil top; `cohesion_coeff 1.5e3` (4e3 bogs); straight entry/exit with only a gentle mid-weave; speed ~4.5, ease the climb to ~4.0; extend the computational domain past the climb-out |
| Shallow recessed water pool (flat bed, depth 0.20) | WORKS | raised surroundings + ramps + flat rigid bed at z=0; ~6 m flat-bed margins before/after the water; level entry; wade ~2.5 m/s |
| Deep ramped water basin (descend a ramp INTO deep water) | NOT ACHIEVABLE | fails every variant (deep basin + entry ramp; wider flat bed + 2D route; ramps as FSI BCE bodies). Root cause: a heavy vehicle plunging through an open water boundary at a ramp, and containing water on a slope, both destabilise the SPH. Do NOT keep retrying — use a ramped CRM soil pit or a shallow recessed pool instead |

## Vehicle Spawn — Origin Offset and Patch Margins

`chassis_body.GetPos()` is ~1.6 m BEHIND the `Initialize` reference position (Polaris origin offset). Spawning at the back edge of a rigid patch puts the REAR wheels off the patch → free-fall (z → −300) → the wheels leave the computational domain → `calcHashD` SIGABRT. Spawn with margin so ALL wheels are on the patch (e.g. start at the 2nd path waypoint, not the 1st).

## Nondeterministic NaN — Retry Discipline

Vehicle-in-CFD-water blows up nondeterministically (`derivVel is NAN` / `particle density is NaN` mid-ford) even with the stable parameters: ~60% success per run → ~97% with a 4–5× retry loop. The ramped CRM pit is likewise nondeterministic at the fast ramp-climb (~20–40% NaN; easing the climb speed 4.5 → 4.0 helps). Failures are independent — wrap the run in a retry loop (re-run up to 5× until the output artifact exists) instead of chasing 100% determinism.

## Drive-Through Missions — the FREEZE Architecture (supersedes RegisterVehicle)

The canonical `RegisterVehicle` loop fits short runs where the vehicle LIVES on the SPH. For a
long mission that merely CROSSES a small SPH patch (outdoor_ring_softsoil: 240 s lap, ~12 s in
mud), use the validated FREEZE architecture instead:

- **Never `RegisterVehicle`** — its MBD stepping callback conflicts with self-stepping (CPU-NaN
  class). Couple wheels via `crm.AddRigidBody(spindle, geom, False)` only.
- **`vehicle.Advance(dt)` every loop; `crm.Advance(dt)` only until the crossing completes**, then
  freeze (never call it again): zero GPU execution afterwards = zero crash surface for the rest
  of the mission. Freeze ~1 s AFTER the last wheel clears the patch (freezing mid-coupling hands
  the tail to nothing — see the hand-off law below).
- At the freeze instant, empty each registered body's FSI accumulator: only `crm.Advance`
  refreshes it (`ChFsiInterface.cpp:520`), so after the freeze the last fluid wrench keeps
  acting. Index 0 is not FSI's: a spindle's constructor adds accumulator 0, the suspension
  adds the tire accumulator, and `crm.AddRigidBody` appends FSI's (`ChFsiInterface.cpp:124`).
  Record `n = spindle.AddAccumulator()` immediately before `crm.AddRigidBody(spindle, ...)`;
  FSI's index is `n + 1`, so the freeze calls `spindle.EmptyAccumulator(n + 1)`.
  `CRMTerrain::Synchronize` is ONLY a moving-patch relocator — it does NOT refresh wheel loads.
- Computational domain: tall lid (z≈+8) + `BC_NONE`; splash falls back instead of aborting
  `calcHashD`. `BC_ALL_PERIODIC` crashes 9.0.1 CRM (`cudaErrorIllegalAddress`; not re-tested
  on 10.0 — keep `BC_NONE`).
- Solver: **BARZILAIBORWEIN only** for built-in vehicle + CRM (verified on 9.0.1; not
  re-verified on 10.0 — assume it still holds) — SPARSE_QR/MINRES leave
  the driveline shafts unsolved (car inert), APGD NaNs the SPH settle deterministically. More
  iterations do NOT fix constraint blowups; defend at the trigger level (slew limits, layout).

**The hand-off law (deformable → rigid transitions).** Every exit from a deformable medium onto
rigid ground must be a gentle in-medium ramp (~4-6°) that returns the wheels to rigid support
WHILE STILL INSIDE the medium — plus a crawl-speed exit zone. A bare lip/step (mud-pit edge,
SCM strip rim) is a flip/NaN factory: the tail rides the medium after the nose is out, the
suspension porpoises, and constraint blowups follow (two independent killer classes traced to
this in outdoor_ring_softsoil, incl. the historic "t≈93 CPU NaN" cluster = SCM rim step).

**Control hardening (load-bearing with SMC + BB):** slew-limit BOTH pedals (brake ~+0.002/step,
throttle ~+0.010/step — 0.004 guts bang-bang regulators, 0.010 still crushes threshold
flip-flop hammer); one-way latches instead of raw thresholds (a speed threshold that flip-flops
at 2 kHz hammered one wheel to 37.8 kN → catapult); constant-lookahead line tracking instead of
point-aiming near targets (point-aim yaw diverges on approach); in reverse the heading term IS
the lateral damper (raising centerline gain while cutting heading gain rolls the vehicle).

**Record-mode redraws.** CHRONO_RECORD changes the executed code path (per-frame GPU
readbacks) → all draws re-roll AND the in-mud survival rate can drop sharply (~33% vs ~75%
dryrun in outdoor_ring_softsoil). Budget record retries ×3, gate on the output artifacts being
FRESH (delete stale mp4s before each attempt), and remember same-code-same-seed still replays
bitwise — a parked record draw can be regenerated deterministically.

Worked example: `history/outdoor_ring_softsoil/` (240 s mission: CRM mud + SCM window + dock +
reverse park; 9/12 seeds full-mission parked).

## See Also

- `skills/feature/fsi/SKILL.md` — FSI/SPH fundamentals and the one-SPH-system-per-process limit.
- `skills/feature/fsi/reference/vehicle_ford.md` — full vehicle-fording-CFD-water recipe (rigid bed + water layer, recessed-pool layout, retries).
- `skills/feature/fsi/reference/rendering.md` — rendering SPH particles (OptiX cannot draw SPH/`ChParticleCloud` directly).
- Rigid road → CRM soil and rigid road → water ford in one scene: two coupled-SPH passes (one SPH system per process) stitched into one video.

Part of the pipeline skill — the authoritative **PyChrono 9.0.x → 10.0** migration table. Read when
targeting the report-selected 10.0 runtime and an
API name from a 9.0-era skill or demo raises `AttributeError`. **10.0 is now the default codegen target;**
the 9.0.x forms are kept only as the right-hand "was" column for the ~60 back-catalog demos under
`history/` that still run on 9.0.1.

Environment names and hardware below identify historical verification builds, not
the current runtime selection. Follow [the environment contract](environment.md)
and the user's capability report. Driver/build setup and repair remain user-run;
the compatibility notes do not authorize installing or switching environments.

> **Relabeling policy (single source of truth for future edits):** never claim "verified on 10.0"
> without evidence — an unverified 9.0-era claim becomes "verified on 9.0.1; expected-good on 10.0
> (not re-verified)"; subsystems re-verified here (CPU, OptiX render, FSI) may read "verified on 10.0
> (`pychrono10`)". Historical anchors stay phrased as 9.0.0-era references; SKILL.md
> `compatibility:` frontmatter lines stay untouched.

# PyChrono 9.0.x ↔ 10.0 runtime API deltas

**Verified 2026-07-13 by diffing the two installed envs** (`chrono-agentic` = 9.0.1, `chrono-10` = 10.0.0)
plus the `uwsbel/chrono-rag` index over the 10.0 source (query it with `/rag` or the `search_chrono`
MCP tool). **The headline: 9→10 is largely ADDITIVE — core rigid-body / system / solver / materials /
terrain / driver / FSI-granular-and-CFD are UNCHANGED.** Only a handful of surfaces broke; they are all
below. When a name is not in this table, assume it is unchanged.

## STILL WORKS in 10.0 (do NOT change — these were checked because a version bump usually breaks them)

- `sys.SetGravitationalAcceleration(chrono.ChVector3d(0,0,-9.81))` — unchanged. (10.0 ALSO adds no-arg-ish
  `sys.SetGravityX/Y/Z(v)` shorthands, but the explicit form is fine and portable.)
- `ChContactMaterialNSC/SMC`, `ChContactMethod_NSC/_SMC`; `ChSolver.Type_BARZILAIBORWEIN`,
  `ChTimestepper.Type_EULER_IMPLICIT_LINEARIZED`; `ChBodyEasyBox/Cylinder`, `ChVisualShapeBox`,
  `ChVisualShapeTriangleMesh`, `ChVisualShapeModelFile`, `ChVisualMaterial`, `ChFramed`,
  `ChLinkLockLock`, `ChLinkMotorLinearPosition/RotationAngle`, `ChFunctionSetpoint`.
- `mesh.GetCoordsVertices()` — **unchanged** (only the *index* accessor was renamed; see below).
- Sensor scene lights + background: `manager.scene.AddPointLight(ChVector3f pos, ChColor, range)`,
  `SetAmbientLight`, `SetBackground`, `sens.Background()`, `sens.BackgroundMode_GRADIENT` — all unchanged.
- Vehicle: `veh.SetVehicleDataPath(...)`, `veh.GetVehicleDataFile(...)`, `veh.RigidTerrain`,
  `veh.TireModelType_TMEASY`, all built-in wrappers (`HMMWV_Full`, `MAN_10t`, `FEDA`, `Gator`, …),
  `ChPathFollowerDriver`, `veh.SCMTerrain.SetReferenceFrame` / `.AddActiveDomain`.
- FSI: `fsi.ChFsiProblemCartesian` (+ `.SetActiveDomain`, `.Construct`, `.AddRigidBody`, `.AddBoxContainer`,
  `.SetComputationalDomain`), `fsi.ElasticMaterialProperties`, `fsi.SPHParameters`, `fsi.FluidProperties`,
  `veh.CRMTerrain` (+ `.SetElasticSPH`, `.SetActiveDomain`). **All the avalanche/timber CRM+CFD recipes
  port unchanged.**

## BROKE 9→10 — apply the right column when the runtime is 10.0

| what it does | 9.0.x (back-catalog) | **10.0 (default)** |
|---|---|---|
| ~~triangle-mesh face indices~~ | ~~`GetIndicesVertexes()`~~ | **RETRACTED 2026-09-01 — this rename never happened.** Probed on the live `pychrono10` build: `GetIndicesVertexes` EXISTS and works; `GetIndicesVertices` does **not** exist at all (`hasattr` False). The row was wrong in both directions and `lint_simulation.py` carried a FAIL rule built on it that rejected correct code (observed in multiple runs, each of which needed a workaround). Keep using `GetIndicesVertexes`. Companions confirmed present: `GetCoordsVertices`, `GetCoordsNormals`, `GetIndicesNormals`. |
| other `ChTriangleMeshConnected` renames | `Baricenter`, `getFaceNormals`, `getFaceVertices`, `getAverageNormals`, `getFaceColors` | **`Barycenter`, `GetFaceNormals`, `GetFaceVertices`, `GetAverageNormals`, `GetFaceColors`**. Unchanged in 10.0: `RepairDuplicateVertexes`, `GetTriangleEdgeIndexes` (ChTriangleMeshConnected.h:174,185; same names in 9.0.1; `RepairDuplicateVertices` / `GetTriangleEdgeIndices` raise AttributeError) |
| camera lens model enum | `sens.PINHOLE` / `sens.RADIAL` / `sens.FOV_LENS` | **`sens.CameraLensModelType_PINHOLE` / `_RADIAL` / `_FOV_LENS`** — the bare `sens.PINHOLE` is gone. |
| `ChCameraSensor` ctor arg order (**verified** — the whole tail after the lens reordered) | `ChCameraSensor(body, rate, frame, w, h, fov, samples, lens, use_gi:bool, gamma:float, use_fog:bool)` | 10.0 **inserted a denoiser bool + an `Integrator` enum**: `ChCameraSensor(body, rate, frame, w, h, fov, samples, lens, gi:bool, denoise:bool, integrator, gamma:float, fog:bool)`. **Safe migration: use the 8-arg form** `ChCameraSensor(body, rate, frame, w, h, fov, samples, sens.CameraLensModelType_PINHOLE)` **and set the rest with setters** (`cam.SetGamma(2.2)`, `SetUseFog`, `SetSampleFactor`; there is no `SetIntegrator`). Passing the old `(…, lens, False, 2.2, False)` positionally raises `Wrong number or type of arguments`. |
| camera noise-model enum | (bare filter classes) | camera noise now via `sens.CameraNoiseModelType_*` + `ChFilterCameraNoise*` — introspect if used |
| area / soft light | `manager.scene.AddAreaLight(pos, color, range, du, dv)` | **`manager.scene.AddRectangleLight(...)` or `AddDiskLight(...)`** — `AddAreaLight` is gone. 10.0 adds `AddDirectionalLight` / `AddSpotLight` / `AddEnvironmentLight` too (the old "AddDirectionalLight not present" note is now false). |
| FEA mesh container | `chrono.ChMesh()` | **`fea.ChMesh()`** — `chrono.ChMesh` is gone from the top-level module; `sys.Add(mesh)` still attaches it |
| FEA visual shape | `chrono.ChVisualShapeFEA(mesh)` (mesh as ctor arg) + `sys`/`mesh` accessors | **NOT exposed in the 10.0 Python bindings** (the C++ class exists — no-arg ctor + `mesh.AddVisualShapeFEA(vis)` + nested `DataType::`/`GlyphType::` enums — but the SWIG surface dropped it). **For this repo it does not matter:** OptiX/Blender never rendered `ChVisualShapeFEA` anyway (it renders nothing for it) — FEA is mirrored onto reused `ChBody` node-spheres / deformed trimesh (see `feature/fea/reference/headless_render.md` and memory `sensor-video-pitfalls`). Use that mirror path on 10.0. |
| flexible (2-way) FSI meshes | `fp.AddFeaMesh(...)`, `fp.SetBcePattern1D/2D(...)`, `fp.UseNodeDirections(...)`, `fsi.FsiMesh1D/2D` | **removed / reworked** — the 1D/2D flexible-FSI binding changed; `/rag` "flexible cable FSI 10.0" before building. Rigid FSI bodies (`AddRigidBody`) are unchanged, so the repo's one-way flexible→rigid-proxy recipes are unaffected. |
| deformable/FEA & band-track tires | `veh.ChANCFTire`, `ChReissnerTire`, `ChFEATire`, `ChDeformableTire`, `*BandANCF` track assemblies | **removed from the `veh` module** — rigid + TMEASY/TMsimple/Pac02/Fiala tires are all still present, so every rigid-tire demo is unaffected; only a deformable-FEA-tire demo would need a `/rag` check |
| vehicle JSON sub-readers | `veh.ReadFileJSON`, `ReadVectorJSON`, `ReadColorJSON`, `ReadMaterialInfoJSON`, `ReadCoordinateSystemJSON`, `ReadRSDA/TSDAFunctorJSON`, … | **removed from the `veh` module** — the top-level `veh.ReadEngineJSON` / `ReadTireJSON` / `ReadTransmissionJSON` used by the Polaris/CRM recipe are still present; only demos parsing raw sub-JSON need a `/rag` check |
| top-level checkpoint/util helpers | `chrono.ReadCheckpoint`, `WriteBodies`, `WriteCamera`, `WriteCheckpoint` | reorganised (`chrono.ChCheckpoint` / `CreateOutputDirectory` / `GetChronoTestOutputPath`) — rarely used by generated demos |
| body force accumulators | `body.EmptyAccumulators()`; `AccumulateForce(F, p, local)` | **`idx = body.AddAccumulator()`** once per body; per step `EmptyAccumulator(idx)`, `AccumulateForce(idx, F, p, local)`, `AccumulateTorque(idx, T, local)`. Unchecked index → native crash (ChBody.cpp:378-394); FSI registration adds its own accumulator, use yours |

## ⚠️ Advancing a standalone `ChFsiProblemCartesian` (CORRECTED 2026-07-15, spike v25)

An earlier A/B on this build concluded the standalone wrapper "never advances fluid" — that verdict
was **confounded: the runs had set `SetStepSizeCFD` but never `SetStepsizeMBD`** (note the
lowercase-s spelling — easy to miss). With the full official incantation (`/rag`:
`demo_FSI_ObjectDrop.py`, `pyutest_FSI-SPH_multithread.py`), the raw wrapper works and is the
preferred CFD-water path:
```python
fp = fsi.ChFsiProblemCartesian(spacing, system)   # official MBD partner: ChSystemSMC
fp.SetStepSizeCFD(dt)
fp.SetStepsizeMBD(dt)                             # REQUIRED — omitting it freezes the co-sim
...
fp.DoStepDynamics(5 * dt)                         # ONE co-sim meta-step drives fluid AND MBD
```
That is the migration fact this table owns. The full raw-wrapper calibration — official
water SPH params, hydrostatic init + floater seating, `AddBoxContainer` conventions,
bce-layer count, gate/jet pitfalls, particle telemetry — is owned by
`skills/feature/fsi/SKILL.md` ("Raw-wrapper official-water path" + the Position-convention
and marker-slicing core rules); read the values there, do not copy them from here.

## ⚠️ UPSTREAM BUG in 10.0 — rolling friction makes `ReportAllContacts` blink OFF every other step

**Any non-zero `SetRollingFriction`/`SetSpinningFriction` on a contact material makes
`ChContactContainerNSC::ReportAllContacts` report ZERO contacts on alternate steps**, while
`GetNumContacts()` keeps reporting the true count. Root cause in the shipped source:
`src/chrono/physics/ChContactContainerNSC.cpp:150` — `InsertContact` advances `last_contact`
instead of `last_contact_rolling` in the rolling branch, so `EndAddContact()` truncates the
rolling-contact list.

Reproduced on this build (6 spheres resting on a fixed box, dt = 1e-3, `(GetNumContacts,
ReportAllContacts)` per step):

```
rolling/spinning = 0.002 -> (6,6) (6,0) (6,6) (6,0) (6,6) (6,0) ...
rolling/spinning = 0     -> (6,6) (6,6) (6,6) (6,6) (6,6) (6,6) ...
```

**Why it is expensive.** It fails SILENTLY and in the direction of a plausible physics story: a
contact-census witness reads "0 contacts", a seated body looks like it was never held, and the
obvious diagnosis is a geometry or placement bug. For example, a ball seated in a hand crept out,
invalidating every downstream release and peak witness.

**What to do.** If any witness, gate or control flow reads `ReportAllContacts` — which every
contact-census witness does — set rolling and spinning friction to **0** on the materials of the
bodies being censused. Composite materials take the **MIN** of the pair
(`ChContactMaterial.h:161`), so zeroing ONE side of a pair is enough to route that pair down the
correct branch. If you genuinely need rolling resistance on the censused pair, census with
`GetNumContacts()` plus a geometric proximity test instead, and say in a comment why.

Debounce is not a fix and hides the signal: the blink is every other step, so a naive
"contact intervals" counter also reports a fresh interval every 2 steps (an impact example measured 241
intervals for one strike).

## New in 10.0 worth knowing (not required, but available)

- **VSG visualization** (`ChWheeledVehicleVisualSystemVSG`, `fsi.ChSphVisualizationVSG`) exists in
  10.0 but is OUT OF POLICY, same as Irrlicht — the repo's only render path is the OptiX sensor.
- **Physically-based camera** (`ChPhysCameraSensor`, exposure/vignetting/defocus filters), depth/normal
  cameras, path/volumetric integrators (`Integrator_PATH`, `Integrator_VOLUMETRIC`), and BSDF materials
  (`SetBSDF`, `BSDFType_PRINCIPLED`) — richer sensor realism if a demo asks for it.
- **CRM co-simulation stepping is BROKEN vs the 9.0.1 recipe (verified 2026-08-26).**
  `veh.CRMTerrain.Advance()` and `.DoStepDynamics()` step the SPH side but **never step the
  multibody system** — `RegisterVehicle`'s MBD callback does not fire through the 10.0 Python
  bindings, `AttachMultibodySystem` does not help, and `sysMBS.GetChTime()` stays at 0.0. Fails
  SILENTLY (clean exit, no exception; a `GetChTime()`-bounded loop spins forever). The 10.0 loop
  must call `terrain.DoStepDynamics(step)` + `vehicle.Advance(step)` + `sysMBS.DoStepDynamics(step)`
  explicitly. The bundled `demo_VEH_CRMTerrain_WheeledVehicle.py` carries the same defect. Full
  recipe + diagnostic: `skills/feature/vehicle/terrain/reference/crm.md`.
- **`fsi.SPHParameters.kernel_threshold` does not exist on 10.0** — the attribute is
  `free_surface_threshold` (matches the bundled 10.0 demo). Setting the old name is an
  AttributeError at CODEGEN time.
- **`sens.ChCameraSensor`'s full 10.0 ctor takes 13 positional args** and is the ONLY way to
  enable GI: SWIG exposes no `SetIntegrator` / `use_diffuse_reflect` setter and **rejects keyword
  arguments** entirely. The binding accepts 6 to 13 positional arguments, in declaration order.
- **CRM terrain params objects** (`veh.TerrainParamsCRM/SCM/Rigid/Granular`, `WheelBCECreationCallback`) —
  a structured alternative to the manual `SetElasticSPH`/`SPHParameters` calls; the manual calls still work.
- FSI marker color callbacks (`ParticleVelocityColorCallback`, …) and `RheologyCRM_MU_OF_I/_MCC`.

## Runtime status — historical Linux OptiX compatibility evidence

Read the current hardware/backend from the user-generated capability report;
do not infer it from these historical machines. For Linux OptiX, the verified
driver/build compatibility branches were:

- **Driver R590+** (this checkout since the 2026-07-18 upgrade to 595.71.05): the stock
  projectchrono conda `pychrono10` package runs the FULL stack — CPU physics, vehicle +
  `RigidTerrain` + TMEASY, mesh (the `GetIndicesVertices` "rename" is RETRACTED — see the table), `fea.ChMesh`,
  **OptiX sensor render** (renders real pixels), and **FSI/CRM GPU SPH** — verified
  end-to-end 2026-07-18.
- **Driver R580**: every projectchrono conda 10.0.0 build (446..677) compiles `Chrono_sensor`
  against **OptiX 9.1.0**, which needs an **R590** driver — the conda `ChCameraSensor` aborts
  at engine creation with `OPTIX_ERROR_UNSUPPORTED_ABI_VERSION` (root cause diagnosed by
  reading the official `build.sh`). The conda build's **CPU + FSI are actually fine** — an
  earlier "FSI segfaults" claim was a bug in a probe script, not the build; only OptiX render
  was ever broken. Two verified fixes: **upgrade the driver to R590+** (signed prebuilt module,
  e.g. `nvidia-driver-595` + `linux-modules-nvidia-595-generic-hwe-24.04`; verified 2026-07-18),
  or **rebuild from source** against OptiX 9.0 headers (ABI-compatible with R580), installing
  OVER the conda `.so` (full stack verified 2026-07-13 on the original R580 box; the helper
  script `build_pychrono10_from_source.sh` was retired from `scripts/` — recover it from git
  history, and match `CHRONO_CUDA_ARCHITECTURES` to the local card first:
  `nvidia-smi --query-gpu=compute_cap`).
- The historical `pychrono10` verification environment was pure 10.0. Use the
  current report's interpreter and execution prefix, regardless of its env name.
- OptiX sensor render is **headless** (no `LD_PRELOAD`/`DISPLAY` recipe needed — that recipe was only for
  9.0.1's *Irrlicht* path). When running several GPU jobs concurrently, gate them through the
  `GPU_SLOTS` flock pool (`/tmp/chrono_gpu.<i>.lock`; FSI/SPH always 1).
- A conda 9.0.1 env (`chrono-agentic`) may still exist but is no longer the target; author + run 10.0.

## Skill-vs-source deltas found by retrieval

- **`ChScene.AddDirectionalLight(color, elevation, azimuth)` takes a SUN POSITION, in radians**
  (`src/chrono_sensor/optix/scene/ChScene.cpp:86` → `light_dir = {cos(el)cos(az), cos(el)sin(az),
  sin(el)}`; `ChScene.h:67` documents them as the angles the light comes *from*). `baseline/render`
  asserted the opposite until 2026-09-02; the observation behind that claim (a −7…+26 sweep black at
  both ends) was degrees fed into a radians parameter. Corrected in `baseline/render/SKILL.md`.
- **Multi-light banks only sum on `integrator=LEGACY`.** `camera_legacy_shader.cuh:297` accumulates
  over all lights; `camera_path_shader.cuh:115` assigns `prd_camera->color` inside the light loop
  and zeroes it on an occluded sample, so an N-light soft-shadow bank collapses on `PATH`. Ambient
  is added only when GI is off (`+= use_gi ? gi : ambient`).
- **`ChScene.GetLights()` returns an opaque SWIG vector with no `len()`** — count lights by the ids
  `AddDirectionalLight` returns, not by measuring the container.

## How to check anything not listed

Diff-introspect (`hasattr` on both envs), or ask the RAG:
```
/rag <question>                 # MCP search_chrono over the 10.0 source, or:
python3 scripts/runtime/rag.py search "ChXxx method in pychrono 10"
```

## `ChSolver::GetTypeAsString()` — the instance call cannot bind

`ChSolver.h` declares BOTH `std::string GetTypeAsString() const` and
`static std::string GetTypeAsString(Type)` (`ChSolver.cpp:72`). SWIG merges the two into a
single dispatcher, so the zero-argument INSTANCE form fails at runtime:

```
TypeError: Wrong number or type of arguments for overloaded function 'ChSolver_GetTypeAsString'.
  Possible C/C++ prototypes are:
    chrono::ChSolver::GetTypeAsString() const
    chrono::ChSolver::GetTypeAsString(chrono::ChSolver::Type)
```

The error text lists a no-argument prototype it will not actually accept, which is why it
reads like a build problem rather than a binding one. Use the static form:

```python
chrono.ChSolver.GetTypeAsString(sys.GetSolver().GetType())   # -> 'BARZILAIBORWEIN'
```

This can fail during setup or in a closing diagnostic AFTER the entire solve is paid for. When you
patch one occurrence of a SWIG overload error, grep for the rest.

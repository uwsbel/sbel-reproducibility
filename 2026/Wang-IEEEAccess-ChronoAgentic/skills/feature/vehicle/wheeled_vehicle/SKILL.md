---
name: wheeled-vehicle
description: Set up catalog wrapper vehicles (HMMWV / CityBus / FEDA / Kraz / Polaris JSON) with engine, transmission, drive, steering, and tire settings, owning the ChSystem correctly. Read when a scene names HMMWV, Sedan/BMW, CityBus, FED-Alpha, Gator, Kraz, UAZ, ARTcar, MAN, Polaris, M113, or any `veh.WheeledVehicle` JSON vehicle.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: veh
  tier: feature
  set: skills
---

# Skill: Wheeled Vehicle Setup

Create PyChrono catalog wheeled vehicles without losing system ownership,
subsystem updates, or the headless sensor-cam render path. Code style is governed
by `skills/baseline/code_style/SKILL.md`; the canonical codegen contract is
`skills/baseline/code_style/reference/codegen_contract.md`.

## Fast path

1. Identify the catalog wrapper from the prompt (see table). Use the EXACT wrapper named.
2. Set data paths, create the wrapper (NO system arg for self-owning wrappers),
   `SetContactMethod`, `SetChassisCollisionType(veh.CollisionType_NONE)`,
   `SetChassisFixed(False)`, `SetInitPosition`, tire type/step, then `Initialize()`.
3. After `Initialize()`: get `system = wrapper.GetSystem()`, set BULLET on it,
   `print("VEHICLE MASS: ", wrapper.GetVehicle().GetMass())`, then set visualization types.
4. Add the `ChSensorManager` + review camera (`baseline/render` owns the policy;
   chassis-mounted cameras: `feature/sensor/camera`) and run the headless
   Synchronize/Advance loop (Core rules below).

Canonical per-demo defaults (art/citybus/feda/gator/hmmwv/kraz/m113/man/sedan/uazbus/veh_app): see reference/canonical.md.
Per-wrapper recipes (HMMWV / CityBus / FEDA / Reduced): `reference/wrappers.md`.
M113 tracked vehicle: `reference/tracked_m113.md`. Custom JSON (Polaris) +
chassis-height + footprint asserts: `reference/custom_json.md`.
Visualization-type detail + chassis collision: `reference/visualization.md`.
Full allowed/forbidden API list: `reference/api.md`.

## Catalog wrapper names (all verified present on 10.0, `pychrono10`)

When the prompt names a vehicle, use its catalog wrapper directly; never drop it
or substitute a guess. All of these (except as noted) construct with no system
argument and own their own `ChSystem`:

| Prompt vehicle | Wrapper | Notes |
|---|---|---|
| HMMWV | `veh.HMMWV_Full()` | full model; `veh.HMMWV_Reduced(sys)` takes a system |
| Sedan / BMW | `veh.BMW_E90()` | the sedan demo uses BMW_E90 |
| City bus | `veh.CityBus()` | |
| FED-Alpha | `veh.FEDA()` | |
| Gator | `veh.Gator()` | |
| Kraz truck | `veh.Kraz()` | tractor-trailer — subsystem/visual attach goes through `vehicle.GetTractor()`, NOT `GetVehicle()` |
| UAZ bus | `veh.UAZBUS()` | |
| ARTcar | `veh.ARTcar()` | |
| MAN 10t | `veh.MAN_10t()` | |
| Polaris | `veh.WheeledVehicle(json)` | JSON vehicle — see `reference/custom_json.md` |
| M113 tracked | `veh.M113()` | TRACKED, not wheeled — see `reference/tracked_m113.md` |

Every wrapper above is verified present on the 10.0 runtime (`pychrono10`,
introspected) and in the 9.0.x back-catalog builds. Use the EXACT
wrapper the prompt names; never substitute, and never write a comment claiming a
catalog wrapper is missing. When unsure of a constructor signature, introspect
(`"$CHRONO_PY" -c "import pychrono.vehicle as veh; help(veh.MAN_10t)"`).

### Constructor decision

1. Wrapper vehicle on terrain (`HMMWV_Full`, `CityBus`, `FEDA`): create with no args, initialize, get `system` from the wrapper.
2. `HMMWV_Reduced(sys)`: the only wrapper variant that takes a system.
3. Custom JSON vehicle as the whole standalone scene: `veh.WheeledVehicle(json_path, chrono.ChContactMethod_SMC)`.
4. Custom JSON vehicle sharing a pre-existing `sysMBS`: `veh.WheeledVehicle(sysMBS, json_path)`.

FSI/shared-system scenes use choice 4. The standalone JSON/contact-method overload
creates a separate system, so advancing the intended FSI/MBD system leaves that
vehicle behind. For CRM coupling, also read the version-specific loop in
[the CRM reference](../terrain/reference/crm.md#simulation-loop--version-dependent-read-this-before-writing-the-loop).

## Core rules (Hard Rules)

- Set the data paths and print the vehicle mass; every STANDALONE catalog-vehicle truth
  does. EXCEPTION: vehros ONLY — its truths set NO collision system and print NO mass
  banner; follow the matched canonical.md instead of injecting these (a baseline model
  was deducted −15 for ADDING the BULLET line a reference lacked). The sensor-centric
  veh_app truths DO call `GetSystem().SetCollisionSystemType(Type_BULLET)` — keep it. At the top of the scored core, before creating the vehicle:
  `chrono.SetChronoDataPath(chrono.GetChronoDataPath())` and
  `veh.SetVehicleDataPath(chrono.GetChronoDataPath() + 'vehicle/')`. After `Initialize()`
  (once the vehicle handle exists), emit the diagnostic the truths print:
  `print("VEHICLE MASS: ", vehicle.GetVehicle().GetMass())`. These are scored
  core, not review-only; they must survive the strip.
- Data-path / data-file API names (10.0, the default runtime): the correct names are
  `veh.SetVehicleDataPath(...)` and `veh.GetVehicleDataFile(...)`. On 10.0,
  `veh.SetDataPath` and `veh.GetDataFile` do **NOT** exist; writing them raises
  AttributeError. (Those short forms are the 9.0.0-era names the truth demos use —
  see `skills/baseline/pipeline/reference/pychrono_10_deltas.md`.)
- Do not pass a pre-created `ChSystem` to `HMMWV_Full`, `CityBus`, or `FEDA`.
  These wrappers create and own their system internally. A SECOND vehicle in the same
  scene MUST share the first vehicle's system: `veh.BMW_E90(mainveh.GetSystem())`,
  never a bare `veh.BMW_E90()` (a fresh wrapper owns an **orphan-system** and the second
  vehicle ends up in a separate world, invisible to the shared terrain/contact).
- `SetChassisFixed(False)` before `Initialize()` is MANDATORY. A fixed
  chassis never moves; every catalog-vehicle truth sets it false explicitly.
- Default rigid-terrain catalog vehicles to `chrono.ChContactMethod_NSC`
  (`SetContactMethod(chrono.ChContactMethod_NSC)`) and build patches with
  `chrono.ChContactMaterialNSC()`; this matches the rigid-terrain truths (hmmwv,
  sedan, citybus, feda, gator, kraz). SMC exceptions (truth-verified):
  `M113` (tracked) uses SMC, and SCM/deformable-terrain scenes use SMC. Always pair
  the material type with the method (NSC with `ChContactMaterialNSC`, SMC with `ChContactMaterialSMC`).
- `SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)` on
  `vehicle.GetSystem()` AFTER `Initialize()` is REQUIRED in the scored core for
  any contact/terrain scene (truth does this immediately after `Initialize()`).
  See `skills/baseline/system/SKILL.md` for the general **BULLET** rule.
- For wrapper vehicles, call `Initialize()` before `Set*VisualizationType(...)`.
- Write the main loop inline (see "Simulation loop" below). Advance the full
  vehicle subsystem stack (driver, terrain, vehicle); never just the raw
  `ChSystem`, or driver/terrain/tire/powertrain never step.
- Do not assert `vehicle.GetSystem() is sysMBS` in Python. Some PyChrono
  builds return a different wrapper/base pointer even when the 2-arg shared
  system constructor is correct. Verify by behavior/body registration instead.
- When the prompt requests a specific tire model, set it explicitly with a
  comment naming the requested model, e.g.
  `veh.SetTireType(veh.TireModelType_RIGID)  # prompt: rigid tire`. NOT every catalog
  wheeled vehicle supports every tire model: **`veh.BMW_E90` ships NO rigid tire**
  (only `BMW_E90_TMsimpleTire*`; asking for RIGID prints "Unsupported Tire Model
  Type! Switching to TMeasy." on stdout and SILENTLY continues on TMEASY —
  ros_city_drive iter_002/live, cost a post-accept fix). **`veh.Sedan` ships a real
  `Sedan_RigidTire`** — use it when a sedan needs rigid-tire collision geometry
  (prop-strike demos, real-time live loops at 5 ms where TMEASY diverges without a
  substep). After any `SetTireType`, grep the run log for "Unsupported Tire" —
  the fallback is silent in the exit code.

### VisualizationType is `chrono.*`, CollisionType is `veh.*` (session-critical)

On the 10.0 runtime (`pychrono10`, verified by introspection) `VisualizationType_*`
lives on `chrono.*`, while `CollisionType_*` / `TireModelType_*` stay on `veh.*`.
`veh.VisualizationType_*` and `chrono.CollisionType_*` do **NOT** exist and raise
`AttributeError`. So `Set*VisualizationType(chrono.VisualizationType_MESH)` and
`SetChassisCollisionType(veh.CollisionType_NONE)`. Detail: `reference/visualization.md`.
(9.0.0-era back-catalog only: both enums lived on `veh.*` there, so old truths spell
`veh.VisualizationType_MESH`.)

### Tire choice (TMEASY for SCM)

| Context | Tire choice |
|---|---|
| RigidTerrain road | `RIGID` or `TMEASY` |
| SCM deformable terrain | `TMEASY`, `PAC02`, or `FIALA`; also call `SetTireStepSize(step_size)` |

Do not use wrapper default rigid tires on SCM if the vehicle must actually
drive; wheels spin with little chassis translation. For SCM with non-rigid tire
force models, see `skills/feature/vehicle/terrain/SKILL.md`.

**SCM + HMMWV pitfall**: the `HMMWV_Full` default tire is RIGID and the car won't
move on SCM at any throttle — call `SetTireType(veh.TireModelType_TMEASY)` +
`SetTireStepSize` for SCM when the tire choice is unspecified and driving is required.
An explicit RIGID request keeps RIGID; disclose a stalled record-time limitation
instead of substituting a tire. Canonical-demo treatment:
[terrain reference](../terrain/reference/canonical.md).

**Prop-strike demos need REAL collision geometry (ros_city_drive iter_000):** TMEASY /
PAC force-model tires have NO Bullet collision shape, and `SetChassisCollisionType(
veh.CollisionType_NONE)` removes the chassis box — that vehicle then has ZERO collision
geometry and drives straight THROUGH dynamic scene props (they never move; the
telemetry shows 0 m displacement while the video shows the car passing through them).
For any demo whose objective is striking/pushing/knocking props:
`SetTireType(veh.TireModelType_RIGID)` (real tire geometry) and/or
`SetChassisCollisionType(veh.CollisionType_PRIMITIVES)` (bumper contact). Not
mechanically lintable — whether props must be struck is plan semantics, and
TMEASY+NONE is correct for avoid-not-crash scenes.

### Chassis spawn height / footprint assert (pitfall)

The chassis-frame origin is NOT the geometric center for every vehicle (Polaris =
front axle at x=0, rear at x=-2.7153; HMMWV/Sedan = geometric center). Derive Z as
`chassis_init_z = support_top_z + suspension_ref_height`, then assert the actual
world-frame spindle/wheel-bottom footprint inline immediately after `Initialize(...)`
(read `GetSpindlePos`, not `GetTotalAABB`). Full derivation + assert code:
`reference/custom_json.md`.

## Simulation loop: Synchronize + Advance order (scored core)

The scored core is the HEADLESS time-bounded Synchronize/Advance loop (form owner:
`skills/baseline/render/reference/loop_variants.md`). The ORDER is fixed — driver,
terrain, `vehicle.Synchronize(time, driver_inputs, terrain)`; then Advance all
three; then `manager.Update()` exactly once per step. All `Synchronize` calls are
MANDATORY (dropping any means the vehicle never receives driver/terrain inputs).
`vehicle.Advance` steps the wrapper-owned `ChSystem`, so do **NOT** also call
`system.DoStepDynamics(...)` (double-steps, desyncs subsystems).

Scripted-driver demos keep the inputs in the scored core (do **NOT** defer to
review-only): when the truth's own scored core scripts the driver, e.g.
`driver.SetThrottle(0.5)` (uazbus), `driver.SetThrottle(0.8)` (m113), or a
`ChDataDriver`/`ChDriver` schedule, write those lines un-tagged in this loop.
Only the interactive-driver case (`ChInteractiveDriver` with no scripted
maneuver; 9.0.0-era truths: `ChInteractiveDriverIRR`) defers driving to a
`# review-only` block. See
`skills/feature/vehicle/driver/SKILL.md`.

```python
time_end = 20.0
while hmmwv.GetSystem().GetChTime() < time_end:
    time = hmmwv.GetSystem().GetChTime()
    driver_inputs = driver.GetInputs()

    driver.Synchronize(time)
    terrain.Synchronize(time)
    hmmwv.Synchronize(time, driver_inputs, terrain)   # tracked: 2-arg, no terrain

    driver.Advance(step_size)
    terrain.Advance(step_size)
    hmmwv.Advance(step_size)          # advances the wrapper-owned system

    manager.Update()                  # sensor pump: exactly once per step
```

Do not call `system.DoStepDynamics(step_size)` here; `hmmwv.Advance(step_size)`
already advanced the system, and double-stepping desyncs the subsystems. The
legacy window loop (`while vis.Run():`, throttled `BeginScene/Render/EndScene`,
`vis.Synchronize`/`vis.Advance`, `ChRealtimeStepTimer().Spin`) is 9.0.x
back-catalog / user-window override only — owner:
`skills/baseline/render/reference/api.md`.

> Review-only: `import pipeline_runtime as rec` / `rec.*` calls are `# review-only`
> (stripped at ACCEPT). The diagnostic `print("VEHICLE MASS: ", ...)` and the
> Synchronize/Advance loop are scored core. See `skills/baseline/code_style/SKILL.md`.

## Measured platform facts (pychrono10 conda build — probe-verified, use instead of re-probing)

PLAN reads this table before assuming a mass, a cruise speed or an origin convention;
CODEGEN asserts against it. Values measured after `SetTireType(TireModelType_RIGID)` +
`Initialize()` on flat `RigidTerrain`, straight `ChPathFollowerDriver`, 2026-09-01.
Add a row when you probe a platform that is missing here.

| wrapper | total mass | wheelbase | tire r | `SetInitPosition` origin | flat-ground cruise |
|---|---|---|---|---|---|
| `veh.CityBus` | **14,974.2 kg** | 7.184 m | 0.525 m | **FRONT AXLE** — chassis body sits 4.0 m behind it, vehicle ~12 m long | **11.5 m/s at throttle 1.0** — it cannot hold a 15 m/s setpoint; plan the schedule from 11.5 |
| `veh.Sedan` | **1,686.0 kg** | — | 0.3364 m | geometric centre | 14.7 m/s at ~11 % throttle for a 15 m/s setpoint |

Steering limits (Chrono 10 source, not probed): the HMMWV wheelbase is 3.378 m (axles at ±1.689 m,
`HMMWV_VehicleFull.cpp`) and its Pitman arm stops at 30° (`HMMWV_PitmanArm.cpp:35`), so no path tighter than
about `3.378/tan(30°)` ≈ 5.9 m is steerable. The Sedan wheelbase is 2.776 m; its rack-pinion `m_maxAngle` is a
rack ratio, not a wheel angle, so derive its limit before committing a radius.

Consequences to account for when planning arrival times: a bus spawned to arrive "at 15 m/s" reaches
the span late and is still on it at `time_end`; a contact-patch witness must use
`x_spindle ± r_tire`, not the chassis extent (the nose overhangs the front axle by ~2 m and
puts no load into the structure).

### Spawn height is `tire_r - min(spindle_z)` in the INIT frame — never the demo's `initLoc`

`SetInitPosition` takes a chassis REFERENCE frame, and the spindles sit ABOVE it at the
design suspension state. So the ref height that rests the wheels on a road at `z = 0` is
`chassis_ref_z = tire_r - min(spindle_z_in_init_frame)`, seating the LOWEST spindle exactly
at the tire radius — wheels in contact, no penetration, no spawn preload. Seating the front
pair instead buries the rear tires by the front/rear difference.

Measured for `veh.Sedan`: spindle offsets **+0.1301 m front / +0.1250 m
rear** above the init frame, tire r 0.3364 → **`chassis_ref_z` = 0.2114 m**, and the
ref→COM offset is a further **+0.200 m** (body z 0.4114). A headlight rendering example spawned at 0.525 — the
value from `examples/vehicle/models/Sedan.py`, whose `initLoc z = 0.5` is a DELIBERATE DROP
in a demo, not a spawn-height source — and its own footprint assert fired at setup with
spindle z 0.6551 vs tire r 0.3364, i.e. the car hanging 0.32 m in the air. That assert is the
witness working: fix the height, never relax the assert and never move the road plane (the
scene's cameras, projections and photometry are all built on road top `z = 0`).

Do NOT read the bundled sedan JSON data files for this: they describe the JSON sedan, not
`veh.Sedan` (centroid 0.7 vs the measured 0.200, unloaded radius 0.3266 vs 0.3364).
A wrong `chassis_ref_z` also silently moves every chassis-referenced camera and emitter —
in the headlight rendering example the chase camera would have ridden 0.31 m above its planned world z.

## Allowed API (concise)

- Self-owning wrappers (no system arg): `veh.HMMWV_Full()`, `veh.BMW_E90()`,
  `veh.CityBus()`, `veh.FEDA()`, `veh.Gator()`, `veh.Kraz()`, `veh.UAZBUS()`,
  `veh.ARTcar()`, `veh.MAN_10t()`, `veh.M113()` (tracked).
- System-taking / JSON: `veh.HMMWV_Reduced(sys)`,
  `veh.WheeledVehicle(json_path, chrono.ChContactMethod_SMC)` (standalone),
  `veh.WheeledVehicle(sysMBS, json_path)` (shared).
- Data files: `veh.GetVehicleDataFile(path)` / `veh.SetVehicleDataPath(path)` ONLY
  (NOT `GetDataFile` / `SetDataPath` — those are the 9.0.0-era names, AttributeError
  on 10.0; see `skills/baseline/pipeline/reference/pychrono_10_deltas.md`).
- Contact/collision: `chrono.ChContactMethod_NSC` / `_SMC`,
  `chrono.ChCollisionSystem.Type_BULLET`, `chrono.ChRealtimeStepTimer().Spin(step_size)`.
- Enums: `chrono.VisualizationType_*` (9.0.0: `veh.*`), `veh.CollisionType_*`,
  `veh.TireModelType_*`, `veh.EngineModelType_*`, `veh.TransmissionModelType_*`,
  `veh.DrivelineTypeWV_*`, `veh.SteeringTypeWV_*`.

Full allowed/forbidden lists and the complete enum set: `reference/api.md`.

## Reference

- `reference/wrappers.md` — full HMMWV / CityBus / FEDA / Reduced HMMWV recipes.
- `reference/tracked_m113.md` — M113 tracked vehicle (no tires, tracked vis, 2-arg Synchronize).
- `reference/custom_json.md` — custom JSON (Polaris) constructors, full setup, chassis-init-height, footprint asserts.
- `reference/visualization.md` — per-subsystem visualization types, the enum namespace rule, chassis collision (its vehicle-specific Irrlicht visual-system section is LEGACY — window override only).
- `reference/api.md` — full API contract (allowed/forbidden constructors, all constants).

### Skill dependencies

- `skills/feature/vehicle/terrain/SKILL.md` — terrain creation and SCM tire collision cylinders.
- `skills/feature/vehicle/driver/SKILL.md` — driver classes and schedules.
- `skills/baseline/render/SKILL.md` — headless render policy (+ `skills/baseline/render/reference/loop_variants.md` for the vehicle loop form).
- `skills/baseline/system/SKILL.md` — the general BULLET collision-system rule.
- `skills/baseline/code_style/SKILL.md` and `skills/baseline/code_style/reference/codegen_contract.md` — canonical inline loop / review-only patterns.

## If you pass your OWN ChSystem to a wrapper, YOU must step it

`ChVehicle::Advance` steps the system **only when the wrapper owns it**:
`if (m_ownsSystem) { m_system->DoStepDynamics(step, do_collision); }`
(`src/chrono_vehicle/ChVehicle.cpp:241`). The default ctor sets `m_ownsSystem(true)`
(`:44`); the **system-taking ctor sets it FALSE** (`:70`).

So the moment you construct your own `ChSystemSMC` — which you must do to reach any
`ChSystemSMC`-only setter, since `sedan.GetSystem()` returns the base `ChSystem*` and this
build exposes no `CastToChSystemSMC` — `sedan.Advance(h)` stops integrating anything. It
still does the inertia and RTF bookkeeping, so nothing errors.

The failure mode is silent and expensive: `while sysMBS.GetChTime() < t_end` spins forever
at ~190k empty iterations/s. One run burned **11 h 02 m of CPU and wrote zero CSV rows**;
a later profiling pass logged **113 million iterations with `t` pinned at 0.0000** and every
Chrono timer (`GetTimerStep`, `GetTimerCollision`, `GetTimerLSsolve`, …) reading exactly
**0.0 ms** — the tell, because zeroed timers mean `DoStepDynamics` was never entered.

Call `sysMBS.DoStepDynamics(time_step)` yourself, after the module `Advance` calls — the
ordering used by `parsers/yaml_app/run_chrono.cpp:366`, `demo_VEH_CRGTerrain_VSG.cpp:417`
and `demo_ROS_two_managers.py:130`. This is the same family as the CRM co-sim trap where
`CRMTerrain::Advance` never steps the MBD system.

**Put a liveness assert in the scored core**, not just in review-only code: after N steps,
`GetChTime()` must have advanced by ~`N*dt`, else abort. It costs nothing and it converts an
11-hour silent spin into a 2-millisecond failure.

Related: `RigidTerrain::AddPatch` creates each patch body with `make_shared<ChBody>()` and
**never calls `SetMass`** (`RigidTerrain.cpp:156`), so patch bodies keep ChBody's default
**1.0 kg** — see `feature/contact` on why a light fixed collidable mis-sizes SMC damping.
And `RigidTerrain::Initialize()` registers its own `AddContactCallback` when a friction
functor is set; a contact container holds exactly **one**, so that silently REPLACES yours.

## Launching at cruise speed: `SetInitFwdVel` + a plain Python list

A wrapper vehicle initialized with `SetInitPosition(...)` then `Initialize()` starts **at
rest**. For any scenario whose premise is steady cruise — a follower closing on a lead, a
pass, a convoy — that is the wrong initial condition, and it fails in a way that looks like
nothing at all: while both cars are throttle-saturated their speed profiles are IDENTICAL, so
a committed closing rate produces **exactly zero** relative motion. In a vehicle following example the
headlight-to-mirror distance sat at 20.507 m for the whole 1.5 s probe (millimetre wobble from
suspension settle only) and the scored crossing never occurred.

```python
lead.SetInitFwdVel(11.0)                                  # float; seeds the chassis body
lead.SetInitWheelAngVel([11.0 / tire_radius] * 4)         # PLAIN LIST — see below
```

**`SetInitWheelAngVel` will not accept `veh.vector_double`.** It is typemapped to
`std::vector<double>` and `veh.vector_double` is a different SWIG template instantiation.
Tested against the running build:

```
plain Python list           -> ACCEPTED
tuple                       -> ACCEPTED
veh.vector_double([...])    -> REJECTED  TypeError: in method 'Sedan_SetInitWheelAngVel',
veh.vector_double()+append  -> REJECTED  argument 2 of type 'std::vector<double> const &'
```

This raises at BUILD time, before a single step, so it costs a whole launch. `[+v/r]*4` is the
forward-rolling sense (world spindle angular velocity +33.68 about +Y at 11 m/s); note
`GetSpindleOmega` reports the negative of that as a local-axis convention, not a reversed wheel.
At t=0 `GetSpindleLinVel` is still zero — `SetInitFwdVel` seeds the chassis and the suspension
reconciles spindle translation on the first step. That is Chrono's sanctioned idiom; do not
hand-seed spindle velocities, which would be a direct state update on a physical protagonist.

**Follower setpoints: put the follower in trail, not at its own cruise speed.** Giving a
follower its higher setpoint from t=0 closes the gap far faster than a plan's lag model
predicts. In the vehicle following example, 13.0 m/s from t=0 gave an 8 s gap of 6.0 m and 1.4 m clearance against
a committed 9.0 m end gap and a ≥2.0 m bound; initializing both at the LEAD's 11.0 m/s and
letting the follower's controller ramp reproduced the plan's own lag model (gap(8) = 8.99 m vs
committed 9.0) with no committed value moved.

Even so, expect the realized approach to overshoot a hand-derived ramp: the measured effective
τ was 0.78 s against an assumed 1.5 s, worth 1.46 m of extra closing over 8 s. Bound the
scenario with a clearance witness rather than trusting the end-gap arithmetic.

## Drifting a wheeled vehicle: sign, course-vs-yaw, and phase termination

A "car drifts around a corner" scenario is a **closed-loop sideslip regulator**, not a
friction guess, and three separate traps each cost a full authoritative run in a vehicle drift example.

**1. Countersteer sign — Chrono's vehicle frame is +X forward, +Y LEFT, and positive
steering is left** (`ChSteering.h:53`). So in a LEFT-hand drift `beta_r = atan2(v_lat,
v_long)` is NEGATIVE, and a countersteer law written as `steering = -k*beta_deg/…` steers
*further into* the slide. `iteration_000` spun to +242 deg body yaw with the recovery clip
never reachable. The tell before you run: an ASYMMETRIC steering clip (`[-1.0, +0.25]`)
means the author assumed a sign for `beta_r`; verify it against the frame convention, not
against intuition. Correct form is an error regulator about a signed reference:
`steering = clip(k*(beta_deg + beta_ref_deg)/scale, -1.0, +1.0)`.

**2. Score the corner on COURSE, not body yaw.** In a drift the body leads the path by
`|beta_r|`, so a 90-deg corner is a ~126-deg body rotation. A witness bounding body yaw at
[70, 135] fires on the very body angle the drift requires, while a schedule written against
body yaw must keep drifting past 90 deg to actually round the corner. Bound unwrapped
`atan2(v_world_y, v_world_x)` (admitted only above a speed floor — atan2 on a near-stationary
body is ±180 deg noise, which is where the TELEPORT flags come from) and let the body-angle
clause live in the exit witness.

**3. Terminate the drift on the measured event, never on a clock, and never clip the
recovery below the authority the hold phase already used.** `iteration_001` held for a fixed
3.8 s (1.6 s past the corner: yaw was already +127.7 deg at hand-off) and then entered an exit
law clipped at ±0.50 while the hold phase had needed 0.91 — the exit steering sat saturated at
-0.500 for all 3508 remaining samples, sideslip worsened 36 → 60 deg, and the car slid off the
surface. Recovery also needs the drive torque ramped OUT (power oversteer is sustained by it)
and must NOT brake mid-drift, which transfers load off the rear and adds the oversteer being
cancelled. Anchor the phase on a course trigger with a hard timeout that a witness fails
structurally if it fires.

**4. Open-loop `steering = 0` on the approach is not a straight line.** A rear-driven wrapper
under throttle wanders: `iteration_000` reached turn-in at `y = -4.53 m`, yaw -15.6 deg, so the
corner actually driven was ~105 deg starting 4.5 m off line. Run an approach-only lane hold,
disengaged at turn-in — it is not a path follower through the corner, so it does not suppress
the scored phenomenon — and make it falsifiable with an alignment witness at the turn-in
instant.

Not mechanically greppable: all four are relations between a plan's committed law, its
witness bounds and the frame convention — a linter would have to interpret the control law's
sign against the scenario's turn direction, and clip magnitudes are only wrong relative to the
authority a *different* phase demands at runtime. The witnesses above are the mechanical
defence; keep them in the plan, not in the linter.

## Wrapper-vehicle initialization and measurement traps

Every item here cost at least one burned iteration on a `veh.BMW_E90` crash run.

- **NEVER re-set the solver after `vehicle.Initialize()`.** `ChVehicle`'s own constructor
  already installs the vehicle default — `ChSolver::Type::BARZILAIBORWEIN` with
  `SetMaxIterations(150)` (`ChVehicle.cpp:65-67`; `demo_VEH_Wheeled.cpp:103-106` never
  overrides it). A plan-committed `SetSolverType(PSOR)` override under-converges the
  constraint solve so badly that the FRONT axle falls through rigid terrain: a vehicle impact example saw
  the front spindle sink 0.319 → −2.55 m while the rear held at ~0.30, and the chassis
  then catapulted to +37.7 deg of pitch. It reads exactly like a suspension or tire
  failure, so it burned four iterations (two of them chasing a "settle pre-roll" that was
  never the problem) before anyone suspected the solver. Assert the type and the
  iteration budget instead of imposing them.
- **The chassis reference frame is NOT the geometric centre.** For BMW_E90 it sits at the
  FRONT AXLE (axle 0 at x=0, axle 1 at x=−2.75717) while the chassis mesh spans
  x [−3.7173, +0.800] about it, so the geometric centre is `x_ref − 1.4587`. A crash box
  offset by a "geometric centre" constant lands 1.46 m ahead of the visible bodywork and
  the car stops a metre short of what it is supposed to hit. MEASURE the visual-mesh AABB
  (`GetFrameRefToAbs()`, shapes are REF-relative) and anchor to that; never transcribe an
  origin convention.
- **`ChLinkTSDA::GetDeformation()` is EXTENSION-POSITIVE** — it returns
  `m_length - m_rest_length` (`ChLinkTSDA.h:81`, passed through unchanged by
  `ChDoubleWishbone.h:108`). Taking the MAX of that channel scores DROOP, not
  compression. The vehicle impact example committed a "front spring gain" witness meant to evidence a nose
  dive and it passed on the exact opposite motion. Name the sign in the variable or a
  comment at every site that touches it.
- **`enable_stops()` is present but its shape is overwritten.** Both BMW_E90 suspensions
  call `enable_stops(rest ± 0.05)` in their constructors and `LinearSpringForce::evaluate`
  really applies them (`ChForceFunctors.cpp:126-128`) — but the following
  `set_stops(2.0*k, 2.0*k)` replaces Chrono's default progressive ADAMS/Car table with a
  merely DOUBLED LINEAR rate, which at the rear's 37130 N/m makes only ~14 kN even at
  0.19 m of overtravel. That is a soft spring, not a stop: it stores the crash energy and
  returns it. Wrapping each spring TSDA in a `ForceFunctor` that DELEGATES to the
  wrapper's own functor and adds the default progressive table beyond the same declared
  limits cut the post-impact rebound 1.074 → 0.418 m/s and the tire-through-road excursion
  −0.2009 → −0.0424 m in one iteration. Note `ChFunctionInterp` does not extrapolate, so
  the added table saturates past its domain — check the realized overtravel is inside it.
- **A wrapper vehicle held STATIONARY is a degenerate state; do not "settle" it.** Two
  static pre-rolls (with and without braking) both failed to converge, residual vz −2.44
  then +2.23 m/s. Drive the committed law from t=0 and MEASURE the pose you need at a
  cruise instant, then weld any added collision shape there with `BindItem(chassis)`
  (`ChCollisionSystem.h:40` — the documented call for a model changed after init).

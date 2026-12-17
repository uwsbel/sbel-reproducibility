---
name: fsi
description: Mandatory PyChrono FSI/SPH backend whenever water or another liquid causally drives or changes scored motion — flow, buoyancy, waves, splashes, drag, floating, flooding, and fluid-solid interaction — plus SPH granular media. Verified on the pychrono10 run env. Decorative blue surfaces or liquid containers with no liquid physics do not trigger it. Triggers — pychrono.fsi, ChFsiProblemCartesian, SPH, water, liquid, flow, buoyancy, dam break, sloshing, splash, wave, flood, crater, angle of repose.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: fsi
  tier: feature
  set: skills
---

# Skill: Fluid–Solid Interaction (SPH / FSI)

PyChrono FSI is the mandatory backend whenever water or another liquid is a causal
part of the requested physics. Use the user-generated capability report's selected PyChrono 10.0 environment
and declared sensor backend (OptiX or the compatible native Metal build); see
`baseline/pipeline/reference/pychrono_10_deltas.md` for the verified runtime status.
The original truth corpus did not contain FSI, so use this skill's verified APIs
instead of guessing, but the normal PLAN→CODEGEN→RUN-to-PHYSICS→FIRST_FRAME→VIDEO/VLM→ACCEPT journal,
strip, and validation gates still apply. Offline OptiX fluid rendering uses the
explicit cached-snapshot controller profile in `reference/rendering.md`; it is not an
exemption from the first-frame barrier or one-solve provenance.

Static visual water does not trigger an FSI solve: undisturbed water used only as
scenery or an optical medium may remain fixed, collision-free visual geometry.
Container walls are separate solids. Do not mistake a water body that starts at
rest for static visual water: entry, displacement, ripples and subsequent settling
are dynamic responses. Conversely, merely seeing through water does not require
fluid dynamics, and transparency does not prove refraction.

If liquid flow, buoyancy, wave force,
splash, drag, flooding, floating, or fluid-solid response is an objective or causes
the protagonist's motion, it must be SPH/FSI. If the FSI runtime or a required
coupling is unavailable, journal the run as `blocked`; never substitute a sinusoidal
surface, hand-animated particles, analytical buoyancy/drag alone, or scripted body
motion.

Read the fast path and core rules once, then the linked sections for the scene's
numerics, boundaries, measurements and resolution limits. The headings below keep
critical constraints visible without loading every case history. Read relevant API
and rendering references before codegen; do not preload unrelated recipes.

For Blender water, read [water surface reconstruction and optics](reference/blender_water.md): the pipeline draws the surface, and the scene around it must fit: no bank, lip or rim may reach into the liquid.

## Fast path

WCSPH dam break / sloshing / object-drop, selected supported GPU solver:

```python
import pychrono as chrono
import pychrono.fsi as fsi

sysMBS = chrono.ChSystemNSC()
sysMBS.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)

fp = fsi.ChFsiProblemCartesian(initial_spacing, sysMBS)        # e.g. spacing 0.02
fp.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, -9.81))
fp.SetStepSizeCFD(5e-5); fp.SetStepsizeMBD(5e-5)

props = fsi.FluidProperties(); props.density = 1000.0; props.viscosity = 30.0  # wall-impact block; official water = 1.0 (Raw-wrapper path below + reference/vehicle_ford.md)
fp.SetCfdSPH(props)
fp.SetSPHParameters(sph)    # stable block in Core rules, with use_variable_time_step = True
fp.RegisterParticlePropertiesCallback(fsi.DepthPressurePropertiesCallback(free_surface_z))
# ^ the argument is the ABSOLUTE world z of the free surface, NOT a column height:
#   ChFsiProblemSPH.h:479 does p0 = rho*gz*(zero_height - pos.z), once per particle at
#   Initialize. In a tank whose floor sits at z=0 the two numbers coincide, which is why
#   the old `col_height` name never bit; for a charge lifted off the floor (e.g., a glue
#   column at z 0.030..0.130), pass 0.130, not 0.100, or the whole field inits at the wrong
#   pressure and the error reads as a soft flux/drain-rate drift, never as a crash.
#   Assert the p0 the callback implies at your charge bottom against hand arithmetic at
#   build time -- there is no mechanical grep for a wrong scalar here.

fp.Construct(col_size, col_pos, fsi.BoxSide_NONE)              # fluid markers only
fp.AddBoxContainer(tank_size, tank_pos, fsi.BoxSide_ALL & ~fsi.BoxSide_Z_POS)  # open-top walls
fp.SetComputationalDomain(chrono.ChAABB(lo, hi), fsi.BC_NONE)
# BC_NONE gotchas: the AABB must enclose ALL solid BCE markers (vehicle wheels, not
# just the chassis center), and if bce_layers is set it must be (2,2,-1) NOT (2,0,-1)
# — either violation SIGABRTs in calcHashD on the first DoStepDynamics.
fp.Initialize()

meta = 20 * 5e-5
while t < t_end:
    fp.DoStepDynamics(meta); t += meta
```

(World convention, env sourcing, and the record/strip pipeline are owned by `baseline/*`;
this file carries the FSI-specific deltas. **Rendering** is the big one — see
`reference/rendering.md`.)

For a coupled vehicle, read the shared-system constructor rule in
[wheeled vehicle setup](../vehicle/wheeled_vehicle/SKILL.md#constructor-decision)
and, when using CRM, its
[version-dependent advancement rule](../vehicle/terrain/reference/crm.md#simulation-loop--version-dependent-read-this-before-writing-the-loop).
Do not apply a standalone fluid-wrapper loop or a historical callback rule to a
different vehicle/system owner.

## Core rules

### Water must cause motion through the FSI equations

- Couple dynamic rigid bodies through `AddRigidBody` and BCE markers so pressure and
  viscous interaction act over their wetted geometry. Do not calculate a visual
  trajectory elsewhere and replay it as the physical result.
- Advance the SPH and multibody state through the owning FSI/Chrono step. Direct
  per-step `SetPos`, `SetRot`, `SetPosDt`, or `SetAngVel*` calls on a physical
  protagonist are forbidden.
- A prompt-requested paddle, wavemaker, pump, or vehicle driver may provide a physical
  boundary/actuator input, but the liquid response and fluid load remain FSI-solved.
  Record the actuator in the plan; it cannot be introduced merely to force a desired
  animation.
- Retain particle position, velocity, pressure/density diagnostics and the solid load
  or response needed to prove causality. Include a no-fluid/no-forcing control when it
  is the clearest way to distinguish liquid-driven motion.

### Position convention (LOAD-BEARING)

`pos = (center_x, center_y, BOTTOM_z)` for **both** `Construct` and `AddBoxContainer`
(source: `m_offset_bce = pos - (sx/2, sy/2, 0)`). A mismatched floor z buries the fluid in
the wall BCE markers → instant `particle density is NaN` crash on the first step.
`AddBoxContainer` makes **BCE markers only — rigid bodies need their own Bullet floor**;
inset the water block one spacing from the container walls and keep the
`SetComputationalDomain` AABB snug.

### Cylindrical BCE additions share ONE offset — every call must use the same `pos`

Read the applicable [details and evidence](reference/boundary_lessons.md#cylindrical-bce-additions-share-one-offset--every-call-must-use-the-same-pos).

### A container that holds bodies is not a `ChCollisionShapeCylindricalShell`

Bullet treats it as a solid cylinder, so a body inside is pushed out through the wall and
leaves the domain (`calcHashD ... out of boundary`). Build the wall from boxes or a
convex-decomposed mesh; see [rigid bodies](reference/rigid_bodies.md).

### One SPH system per process (HARD LIMIT)

Only ONE SPH system can exist in a process. A second `ChFsiProblemCartesian` (or
`veh.CRMTerrain`) CRASHES with `calcHashD ... out of min boundary` (SIGABRT) — the second
system's hash grid sees the first system's particles (global CUDA SPH state). So SPH granular
soil and SPH water cannot coexist in one continuous sim. To show both: run TWO separate
processes and stitch the videos, or substitute SCM (Bekker–Wong, not SPH) for the soft-soil
zone so only the water is SPH. A `RigidTerrain` patch on the same `sysMBS` coexists fine
with the one SPH system (rigid ≠ SPH).

### Fluid vs BCE markers

`GetFluidSystemSPH().GetParticlePositions()` (and `…GetParticleVelocities()`) returns
**fluid markers first, then BCE wall markers** concatenated. Slice
`[:GetFluidSystemSPH().GetNumFluidMarkers()]` to get fluid only
(fast path: `GetParticlePositionsNumpy()`, same slicing).

### Every SPH scene: `use_variable_time_step = True` and `artificial_viscosity >= 0.1`

Set both in every `SPHParameters` block, whatever recipe it comes from. With the variable
step, the step given to `SetStepSizeCFD` and `DoStepDynamics` is a ceiling: the solver
recomputes each substep from the Courant, acceleration and viscous limits and goes finer
where a disturbance grows, instead of aborting.

Why (rerun of every historical FSI failure, 2026-12-03): 6 of 14 NaN/diverged launches did
not recur when rerun unchanged, so these scenes sit at the edge of stability and GPU
summation order decides; leave margin. Of the 8 that recurred, the variable step alone
cured two (a hull driven across a pool, which had NaN'd at its first step and at 1.45 s);
raising `artificial_viscosity` from 0.02 to 0.1 cured one that the variable step alone made
fail sooner (3.45 s -> 2.05 s) and carried another past twice its crash time. Neither knob
is enough alone: set both. A smaller fixed step is not a substitute: one of the hulls had
an acoustic CFL of 0.03 and still NaN'd.

What neither knob fixes: a crash at the same sim time whatever the step (a spoon dropped
into a glass of water at spacing 0.003, three launches) is in the geometry or the
initial state, not the numerics: look for a body thinner than about two spacings, fluid
pinched between a body and a wall, or markers placed inside a body.

Costs: in most scenes the variable step took the same wall time; in one it ran about
twice as slowly. `artificial_viscosity` damps short waves: for a scene whose subject is a
wake or ripples, stay at 0.1 and resolve the waves with spacing, not with less damping.

### Stable SPH parameters (high-speed wall impact)

Read the applicable [details and evidence](reference/numerics_lessons.md#stable-sph-parameters-high-speed-wall-impact).

### HARD RULE: `sph.initial_spacing` must be set, and must equal the problem's spacing

Read the applicable [details and evidence](reference/numerics_lessons.md#hard-rule-sphinitial_spacing-must-be-set-and-must-equal-the-problems-spacing).

### `viscosity_method` is not interchangeable — CFD rejects BILATERAL at `Initialize()`

Read the applicable [details and evidence](reference/numerics_lessons.md#viscosity_method-is-not-interchangeable--cfd-rejects-bilateral-at-initialize).

### `props.viscosity` is IGNORED under `ARTIFICIAL_UNILATERAL` — only LAMINAR reads it

Read the applicable [details and evidence](reference/numerics_lessons.md#propsviscosity-is-ignored-under-artificial_unilateral--only-laminar-reads-it).

### `AddRigidBodyMesh` is not a drop-in for `AddRigidBodyBox` — it may never finish

Read the applicable [details and evidence](reference/boundary_lessons.md#addrigidbodymesh-is-not-a-drop-in-for-addrigidbodybox--it-may-never-finish).

### An ORIFICE must clear ~2 spacings of BCE bleed on EVERY side, or it is simply sealed

Read the applicable [details and evidence](reference/boundary_lessons.md#an-orifice-must-clear-2-spacings-of-bce-bleed-on-every-side-or-it-is-simply-sealed).

### A `Construct` box has a FLAT bottom; sloped ground does not

Read the applicable [details and evidence](reference/boundary_lessons.md#a-construct-box-has-a-flat-bottom-sloped-ground-does-not).

### The VISUAL container and the PHYSICS container are separate — keep the visual one low

Read the applicable [details and evidence](reference/boundary_lessons.md#the-visual-container-and-the-physics-container-are-separate--keep-the-visual-one-low).

### `max_velocity` is the artificial SOUND SPEED — scale it with the scene, never copy it

Read the applicable [details and evidence](reference/numerics_lessons.md#max_velocity-is-the-artificial-sound-speed--scale-it-with-the-scene-never-copy-it).

## Measuring and reporting a flow

### Report the PEAK of a flow statistic, not its last frame

Read the applicable [details and evidence](reference/measurement_lessons.md#report-the-peak-of-a-flow-statistic-not-its-last-frame).

### `max(z)` measures the SPRAY, not the water

Read the applicable [details and evidence](reference/measurement_lessons.md#maxz-measures-the-spray-not-the-water).

## Rendering — OptiX sensor, surface NOT voxel cubes

Render through the OptiX `ChCameraSensor` (the standing preference). The sensor **cannot**
draw SPH markers or a `ChParticleCloud` directly. Two verified routes: a **sphere proxy**
(fast) and a **reconstructed surface** (realistic). Water = translucent blue surface,
granular = sand-colored opaque — **never voxel cubes**. Full recipe, the splashsurf
reconstruction backend, and the four rules for making an SPH scene read on video:
`reference/rendering.md`.

## A PLUNGING BREAKER (curl + overturn) is NOT reachable at lane resolution

Read the applicable [details and evidence](reference/resolution_lessons.md#a-plunging-breaker-curl--overturn-is-not-reachable-at-lane-resolution).

## A CONTINUOUS FREE LIQUID THREAD is NOT sustainable at lane resolution

Read the applicable [details and evidence](reference/resolution_lessons.md#a-continuous-free-liquid-thread-is-not-sustainable-at-lane-resolution).

## Per-scenario recipes → `reference/scenario_recipes.md`

The core rules above hold for every SPH scene. Seven scene *shapes* carry their own recipe, each
with details that apply only to it — read the one you are building:

| Scenario | Why it needs its own recipe |
|---|---|
| Body drop into still water | `Construct` builds fluid+walls in one call; `density_reinit_steps` must stay at default; for ripples: a round pond, a low drop, a body 13+ spacings across |
| Gentle bore / floating debris | a different official parameter block; hydrostatic init is mandatory |
| Fluid-driven flexible cable or plate | two-way coupling NaN's — separate FEA system + one-way drag |
| Waves / wave tank | `ChFsiProblemWavetank` is unusable from Python; oscillate horizontal gravity |
| Vehicle wade / ford | a diverging run never self-aborts; the loop needs a blow-up probe |
| Drain with a vortex | the water must already turn: a swirl callback; `surface='volume'` |
| Thick liquid poured | a short free thread, LAMINAR viscosity sized to the step, `surface='volume', opaque=True` |

## Allowed API (concise)

- `fsi.ChFsiProblemCartesian(spacing, sysMBS)`; `GetFsiSystemSPH`, `GetFluidSystemSPH`,
  `Construct`, `AddBoxContainer`, `AddRigidBody`, `SetComputationalDomain`, `Initialize`,
  `DoStepDynamics`, `SetStepSizeCFD`, `SetStepsizeMBD`, `SetCfdSPH`, `SetSPHParameters`,
  `RegisterParticlePropertiesCallback`, `SetGravitationalAcceleration`.
- `fsi.FluidProperties`, `fsi.SPHParameters`, `fsi.DepthPressurePropertiesCallback`.
- enums: `BoxSide_NONE|_ALL|_Z_POS`, `IntegrationScheme_RK2`, `EosType_TAIT`,
  `ShiftingMethod_XSPH`, `BoundaryMethod_ADAMI`, `ViscosityMethod_ARTIFICIAL_UNILATERAL`, `BC_NONE`.
- state: `GetNumSPHParticles`, `GetNumFluidMarkers`, `GetParticlePositions`,
  `GetParticlePositionsNumpy`, `GetParticleVelocities`.
- `WriteReconstructedSurface(dir, name)` — compiled out (`#undef CHRONO_HAS_SPLASHSURF`) on both
  builds here; use the `pysplashsurf` bindings instead (`reference/rendering.md`), never a rebuild.

## Reference

- `reference/scenario_recipes.md` — the seven per-scenario recipes (body drop, official-water
  bore, fluid-driven flexible structure, waves, vehicle wade, drain vortex, thick pour).
- `reference/rendering.md` — the render tiers (sphere proxy / reconstructed surface), the
  verified OptiX-sensor caveats, the splashsurf reconstruction backend, and the four rules for
  making an SPH scene read on video.

## A CRM/elastic-SPH plug does NOT hold itself in a straight tube

Read the applicable [details and evidence](reference/resolution_lessons.md#a-crmelastic-sph-plug-does-not-hold-itself-in-a-straight-tube).

## Two impact sites in ONE basin: a half-plane mask does not isolate their fields

Read the applicable [details and evidence](reference/measurement_lessons.md#two-impact-sites-in-one-basin-a-half-plane-mask-does-not-isolate-their-fields).

## A band-occupancy "strand" detector cannot see a broken strand

Read the applicable [details and evidence](reference/measurement_lessons.md#a-band-occupancy-strand-detector-cannot-see-a-broken-strand).

## A SHALLOW POOL (< ~5 spacings deep) has NO boundary-free interior — plan around it

Read the applicable [details and evidence](reference/resolution_lessons.md#a-shallow-pool--5-spacings-deep-has-no-boundary-free-interior--plan-around-it).

## Boundary guards must latch a CROSSING, never test a POSITION

Read the applicable [details and evidence](reference/boundary_lessons.md#boundary-guards-must-latch-a-crossing-never-test-a-position).

## `density_reinit_steps` NEVER rewrites density — it is a diagnostic only

Read the applicable [details and evidence](reference/numerics_lessons.md#density_reinit_steps-never-rewrites-density--it-is-a-diagnostic-only).

## `DepthPressurePropertiesCallback(zero_height)` takes an ELEVATION, not a depth

Read the applicable [details and evidence](reference/boundary_lessons.md#depthpressurepropertiescallbackzero_height-takes-an-elevation-not-a-depth).

## Predict cylindrical lattice counts with C++ rounding, and keep every size an integer of spacing

Read the applicable [details and evidence](reference/boundary_lessons.md#predict-cylindrical-lattice-counts-with-c-rounding-and-keep-every-size-an-integer-of-spacing).

## A parcel LEAVES A TIP by DRAINING, not by pinching — size the fall against the drain

Read the applicable [details and evidence](reference/resolution_lessons.md#a-parcel-leaves-a-tip-by-draining-not-by-pinching--size-the-fall-against-the-drain).

## The drain speed does NOT scale with film depth — along-slope EXTENT is the lever

Read the applicable [details and evidence](reference/resolution_lessons.md#the-drain-speed-does-not-scale-with-film-depth--along-slope-extent-is-the-lever).

## A settled film under ONE marker layer deep LEAKS THROUGH THE FLOOR — and no BC can stop it

Read the applicable [details and evidence](reference/resolution_lessons.md#a-settled-film-under-one-marker-layer-deep-leaks-through-the-floor--and-no-bc-can-stop-it).

## An audit tolerance FINER than the float32 readback error cries wolf

Read the applicable [details and evidence](reference/numerics_lessons.md#an-audit-tolerance-finer-than-the-float32-readback-error-cries-wolf).

## Metal FSI: native motor functions avoid a Python callback deadlock

On the selected Metal build, a dam-opening test stalled at its first
step with an idle worker. Source inspection established the cycle: `ChFsiSystem.cpp`
starts `AdvanceMBS` on a C++ thread and joins it; the generated Metal Python wrapper
retains the GIL during `DoStepDynamics`; a Python `ChFunction` director needs that GIL.
Use native Chrono functions for a prompt-requested actuator on such a build.
`ChFunctionSequence` containing constants and `ChFunctionSine` preserved the approved
half-cosine gate lift exactly and restored progress. Check the installed wrapper before
generalizing this limitation to another build; do not repair the user's environment.

Retain failure telemetry before assertions. This run's next iteration had healthy
density percentiles while a few boundary particles developed negative densities and
extreme velocities. Stream numeric rows, record density minima and maximum speed, and
save the first failing state. The approved change from LAMINAR at `dt=1e-4` to
ARTIFICIAL_UNILATERAL with coefficient `0.2` at `dt=5e-5` completed all three seconds
with positive densities, conserved marker count, and no escaped particles. This is
evidence for that case, not a universal parameter prescription; disclose the numerical
damping and obtain the required plan amendment approval before changing solver values.

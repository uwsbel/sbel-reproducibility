# fsi — rigid bodies (floating blocks, granular cratering, pontoon deck)

Part of the `fsi` skill — read when a scene couples rigid `ChBody` objects to SPH media:
blocks floating on CFD water, blocks cratering CRM granular, or a floating deck that carries
a driven vehicle. All facts verified while building
`history/fsi_blocks_crm_terrain/iteration_001` (blocks) and `iteration_002` (pontoon bridge).
Remember: only **one SPH system per process** (CFD *xor* CRM) — a scene with both media is
two sim passes composited afterwards (see the pointer at the bottom).

## Floating rigid bodies in CFD water (real two-way, not kinematic proxies)

- Register the body with
  `fp.AddRigidBodyBox(body, chrono.ChFramed(chrono.VNULL, chrono.QUNIT), chrono.ChVector3d(sx, sy, sz))`.
- **Density < 1000 → floats.** Timber 500 and foamed-concrete 700 gave 39–59% draft — clear
  freeboard; 600/850 rode too low, some awash. Pick densities that leave visible freeboard.
- **Seat each block with its bottom AT the rest surface** (center z = surface + h/2) so it
  settles into its floating draft gently — no hard drop, no NaN. For one deliberate entry
  splash, dropping a block from +0.30 m with vz0 = −2 works.
- **Block-block Bullet collision MUST be ON** (`EnableCollision(True)` + `ChCollisionShapeBox`,
  restitution 0). With it OFF, lightly-floating blocks drift together, their overlapping BCE
  markers spike the fluid pressure, and a late jet ejects fluid to z ≈ 1.2 m (verified:
  0 particles above 0.6 m with collision ON vs 205 above 0.9 m with it OFF). FSI coupling
  (buoyancy) works regardless of Bullet collision — the collision is block-vs-block only.
- SPH params = the stable block in `SKILL.md` (Core rules) with object-drop overrides:
  step 5e-5, spacing 0.03, `max_velocity` 12.
- **Calm basin vs churned water:** a calm basin with gently seated, collision-ON blocks is
  stable. Free-floating FSI debris in violently wheel-churned water (a vehicle ford) is too
  fragile — reserve real floating rigid bodies for still-water scenes.

## Surge-driven debris on dry ground (a flood that shoves things)

When a dam-break / surge is supposed to PUSH rigid bodies that start on dry ground (flood-
through-a-street, debris-in-a-channel), the failure mode is the opposite of catapulting: the
bodies **do not move at all** (`vdeb == 0.000`, displacement exactly 0). It reads like broken
FSI coupling but usually is **static-friction pinning**, verified on 10.0 (`history/city_fsi_flood`):
- The bodies ARE coupled (`AddRigidBodyBox` -> `AddFsiBody`; fluid flows around them), but the
  surge's horizontal drag never exceeds `mu * (m*g - buoyancy)`, so contact with the rigid floor
  holds them perfectly still. Exactly-zero motion = threshold not crossed, NOT zero force.
- Fixes, in order of leverage: **(1) drop the floor/debris friction to ~0.15** (`mu=0.5` pins
  even light props); **(2) use debris density < 1000** (300–500) so a deep surge also floats them;
  **(3) deepen the water column** (a 1.5 m column washed over the debris with no effect; a 1.9 m
  column at the same spacing shoved 11/12). A too-shallow surge is a thin fast sheet with little
  sustained momentum flux at body height.
- Diagnose with a per-step probe of the fastest body speed AND the local water depth/velocity at
  the debris zone (`n_far`, `depth_far`, `vdeb`) — that distinguishes "no water arrived" from
  "water arrived, body pinned" in one run instead of guessing at the coupling.
- Body-body Bullet collision stays ON (restitution 0) so the shoved debris pile/crush against each
  other and a rigid end-wall (BCE walls do NOT stop rigid bodies — add a real Bullet wall).

## Rigid bodies cratering CRM granular (`SetElasticSPH`)

- To actually **crater + partially bury + push a berm**, the granular must be LOOSE:
  `cohesion_coeff = 0.0` and a soft `Young_modulus = 5e5`. With cohesion 1e3 + Young 1e6,
  heavy blocks just REST ON TOP (the grain top barely moves).
- Even loose, a **flat-bottomed box only buries ~6–11%** — the large contact area gives quick
  bearing support. That reads as "cratered + berm", not deep burial. Slam the blocks for
  effect: drop 0.45–0.6 m, vz0 = −2.5, density 2600.
- **A rigid collision floor under the shallow bed is mandatory** — BCE walls confine the
  markers but do NOT stop rigid bodies.
- Use `ViscosityMethod_ARTIFICIAL_BILATERAL` for granular — the engine warns that
  ARTIFICIAL_UNILATERAL is less stable for CRM (object-drop cratering has run with
  UNILATERAL, but BILATERAL is the safe default).

## Floating pontoon deck that carries a driven vehicle

- Water = `veh.CRMTerrain(sysMBS, spacing)` (spacing 0.06) + `SetCfdSPH`;
  `RegisterVehicle(vehicle)` so `terrain.Advance` steps the SPH and the vehicle together.
- **The deck is the ONLY FSI rigid body**: `terrain.AddRigidBody(deck, deck_geom, False)`,
  where the deck is one buoyant rigid `ChBody` (a wide box). **Never register the wheels as
  FSI bodies** — they ride the deck, not the water. The wheels press on the deck through
  Bullet contact (flat collision box on the deck top).
- **Mooring — two verified options:**
  - *Heave-only:* `ChLinkLockPrismatic` (Z axis) to a fixed anchor — heaves under load, stays
    level and located, rock-solid. Use when you only need bob, no tilt.
  - *Fully-free (6 DOF):* no rigid joint; 4 soft `ChLinkTSDA` spread-mooring springs from the
    deck bottom corners to fixed pool-floor-corner anchors (k ~ 6000, c ~ 7000,
    rest = settled length, `local=True` so the deck attach points are body-local). The deck
    floats/pitches/rolls/heaves on buoyancy; springs resist drift and re-center;
    deck-vs-causeway Bullet contact caps X drift.
- **Pitch is capped by hydrostatics, not mooring.** Waterplane stiffness
  `rho*g*I_wp` (I_wp = W·L³/12) buoyancy-limits tilt regardless of mooring softness: a
  5.4×2.8 deck heaves ~5.5 cm under the vehicle (the dominant, clearly visible floating cue)
  but pitches only ~1–2 deg even fully free. For more visible tilt, cut the waterplane
  (narrower/shorter deck) or reduce tank confinement (wider pool) — do NOT soften the mooring.
- **Pool depth must clear the deck's BCE shell** (`num_bce_layers * spacing` ≈ 0.24 m at
  spacing 0.06): a 0.45 m pool made the deck EXPLODE upward (deck z 0.34 → 3.7). ≥ 0.6 m
  survives, but at 0.6 m the shell sits ~3h from the floor BCE, which stiffens/damps the
  heave; 1.1 m frees it (heave 3 cm → 5.5–7 cm; ~168k particles at spacing 0.06).
- At spacing 0.06 the BCE lifts the solid deck ~0.13 m above the true waterline — extend the
  visual pontoons DOWN to meet the water and raise the rigid banks to the deck's float top
  (~0.33).
- **No init overlap with the approach plates.** The deck collision box must NOT overlap the
  rigid transition plates/causeway at init (both near z = 0.33) — Bullet resolves the overlap
  by launching the deck. Span the pool with a ~0.1 m gap to each causeway edge and DROP the
  plates into place.
- **Settle before driving.** Start the deck ABOVE the water (z = 0.34) so it overlaps no
  fluid/BCE at init, let it settle 1.5 s, then drive. Spawn the vehicle well ONTO the
  causeway — the Polaris `GetPos` is ~1.6 m behind the init position, so a spawn at the edge
  leaves the rear wheels hanging (free-fall).

## Kinematically-driven point excitation resting AT the free surface (not above it)

A rigid body whose *rest* position is exactly tangent to the still free surface — a probe,
tuning-fork tip, or any point-source vibration source touching the water rather than dropping
into it (`history/tuning_fork_water_ripples`, first verified 2026-08-06) — is a third settling
case distinct from both "floats and settles" and "start above, drop, settle": there is no
overlap to resolve and no drop to absorb, so it is tempting to skip settling entirely. Don't:
even with `fp.RegisterParticlePropertiesCallback(fsi.DepthPressurePropertiesCallback(depth))`
(hydrostatic init) in place, `fp.Initialize()` with the body already touching the surface
starts the field measurably out of mechanical equilibrium right at the contact point, and it
rings across the WHOLE domain for seconds — not a localized artifact. Measured: an unmitigated
run's own pre-drive "stillness" self-check (peak-to-peak over a window where the drive envelope
is provably still zero) came back **~90x over** a `<1 mm` target (7.8 mm), and the same noise
was still growing in lockstep at every sampled radius (no radius-dependent arrival delay — ruling
out a real propagating wave) by the end of a 5 s run. This is easy to misdiagnose as "the drive
signal is too weak" or "SPH is just noisy at this resolution" — it is neither; it is un-settled
initialization.
**Fix — pin, settle, then release, with an explicit sim-time reset:**
1. Before `fp.Initialize()`'s driving motor is allowed to move, temporarily swap its motion
   function to `chrono.ChFunctionConst(0.0)` so the body is pinned exactly at rest.
2. Call `fp.DoStepDynamics(meta_step)` in a plain loop for `settle_dur` (~1 s worked here, ~18
   forcing periods at 440 Hz) — long enough for the initial pressure transient to relax, checked
   via a before/after print of the same stillness metric you'll score later.
3. Swap the real motion function back in, then call `sysMBS.SetChTime(0.0)` —
   **mandatory**: `ChLinkMotorLinearPosition` evaluates its function against the *system's* clock,
   not any Python `t` variable, so skipping this resets nothing and the recorded loop starts
   `settle_dur` seconds into the drive's ramp.
4. Re-verify the stillness metric AFTER this fix, not just that the run completes cleanly — the
   settling pre-roll fixed this case's stillness by ~90x (7.8 mm → 0.085 mm) and is what let the
   driven near-tip signal separate from baseline noise (from a ~1.3x margin to a ~150-235x one).
**A body with no motor is pinned by a CONSTRAINT, never by `SetFixed`.** The recipe above pins
at constraint level (swap the motion function) precisely because that leaves the coordinate
count alone. `SetFixed(True/False)` toggles a body's variables between enabled and **disabled**,
which changes the system's active coordinate count and re-indexes every body's offset into the
state vector the timestepper is already carrying. Calling `SetFixed(False)` mid-run to release a
settled body therefore hands the FSI interface someone else's coordinates: in
a stirring example the spoon's 4356 BCE markers (indices >= 113029, exactly the first spoon
marker) teleported ~0.16 m in one step into a flat axis-aligned plane — the quaternion collapsed
toward identity — and `calcHashD` aborted the process with
`Error flag intercepted in SphCollisionSystem.cu:342`. `Setup()` + `ForceUpdate()` do not repair
it. For a motorless body, hold it with a `ChLinkMateFix` to a fixed collision-free anchor and
release it with a single `sysMBS.RemoveLink(latch)`: that changes the CONSTRAINT count, not the
coordinate count, so no body is re-indexed, and it stays a modeled constraint release rather than
a teleport. Gate it — latch drift over the pre-roll and pose continuity across the removal both
measured 0.0 m once correct.

**`ChCollisionShapeCylindricalShell` does not contain anything from the inside.** It derives from
`cbtConvexInternalShape` and exposes a support function, so to generic Bullet it is a convex
*solid* cylinder; the only shell treatment is a cylshell-box algorithm written for tire-on-box
terrain, which handles external contact and documents "if cylinder too far into box, do nothing".
Neither reading contains a box escaping a tube from inside, and no contacts are generated at all —
in the stirring example the spoon crossed the interior radius at t=0.0672 and the exterior at
t=0.0773 with **no impulse at either wall**, and adding a second (outer) shell changed nothing
because the same algorithm ignores it too. Contain a bore with a **segmented solid annulus** —
e.g. 36 boxes at the mid-wall radius carrying the real radial thickness, all on the ONE container
body so there are no body-to-body seams, ~6% angular overlap to close it. Box-vs-box is Bullet's
most robust pair and it contains from both sides. Size the wall so the moving body cannot fit
through it (a 4.5 mm slab cannot enter a 3.0 mm gap) and add a containment canary on the body's
radius rather than waiting for the solver to notice.

**Do not gate on a per-row EXTREMUM over a large marker population.** The stirring example retired three of
them on evidence — a fluid-to-BCE clearance minimum, a per-row maximum marker speed, and a per-row
density extremum — each of which fired on healthy runs while the population statistic beside it
stayed flat. An extremum over ~51k markers measures the worst single marker, which in WCSPH is
almost always a boundary marker: across two runs there, **19 of 20 envelope-violating rows put
their extremum inside one boundary population's kernel support**. Gate a COUNT or a FRACTION,
calibrated between a known-good and a known-diverged run so it demonstrably rejects the failure,
and keep the extremum and its distance to EVERY boundary population printed ungated as the
diagnostic. Measure the distance to every BCE population, not just the container: the stirring example spent
two review cycles on a row called "11.4 spacings from any boundary" that was 11.43 spacings from
the container skirt and **0.34 spacings from the moving spoon shell**.

**The ADAMI/HOLMES boundary-pressure term reads wall ACCELERATION, so a rigid NSC stop injects an
impulse into the fluid.** Both extrapolate with a `rho*(g - a_wall)*r` term; a perfectly rigid stop
makes `a_wall` a one-step spike (1.1e5 m/s^2 in the stirring example), and against `B = rho0*c_s^2/7` Tait
returns tens of percent of density excursion at one to two kernel radii — the measured +46%. Five
iterations of fluid-side levers (proximity-search steps, ADAMI->HOLMES, artificial viscosity) moved
that onset by nothing, because the term that blows up belongs to the SOLID. Soften the contact
(`SetCompliance`) rather than the fluid. Two traps: `CombineCompliance` is `a1 + a2` (compliances
add in series, so each material carries HALF the pair value) while `CombineDamping`/
`CombineRestitution` are `min` (so both materials must be set); and `damping_f` is Rayleigh damping
in units of TIME entering as `qc = norm_dist/(h + alpha)` — at alpha=0.2 s against a 1.2e-5 s step
it weakens the position correction by ~1.7e4, but setting alpha=0 is WORSE, not better: the target
becomes a 14.2 m/s separation in one step, the iterative projection saturates, and the pair comes
out softer still (the stirring example regressed from clean containment to the shaft
interpenetrating the wall). Measure the ACHIEVED stiffness from the settled penetration and report
it; on that scene the NSC contact never converged closer than ~400x below the declared value.

For an explicit `CHRONO_FIRST_FRAME` reproduction diagnostic, shrink (don't skip) the
pre-roll (e.g. 0.05 s). The authoritative cached-snapshot profile does not re-solve:
it performs the full pre-roll/solve once and pauses only after snapshot zero is rendered.

## Rendering these scenes

Out of scope here. OptiX render tiers → `rendering.md`. (The photoreal Blender
pipeline was retired from the repo along with its doc; see git history if needed.)

## Measure the coupled force before you spend a calibration rung (`GetFsiBodyForce`)

The section above ("Surge-driven debris on dry ground") tells you to drop friction when bodies
won't move. That ladder is right for loose debris and **wrong for a stacked structure** — and
either way you should not guess which case you are in. A comparison of small and large
block walls under wave loading required three iterations to resolve this distinction.

- **Read the actual load first.** `fp.GetFsiBodyForce(body)` returns the integrated fluid force
  on a registered FSI body (`ChFsiProblemSPH.cpp:583` → `ChFsiSystem::GetFsiBodyForce(index)` →
  `ChFsiInterface::m_fsi_bodies[i]->fsi_force`). It is a **const reference into live interface
  state** — copy on read (`chrono.ChVector3d(fp.GetFsiBodyForce(b))`) or every stored sample
  aliases the latest step. Print, per structure and per capture frame, the summed Fx/Fz, the
  friction bound `mu*(W - Fz)`, and their ratio. That one line settles "is the solver delivering
  ~200 N or ~10 N?" in a single physics-only pass and replaces an open-ended friction/head search.
  In a block wall example it read 217 N drive vs an 84 N bound (ratio 2.59) for the small structure against
  336 N vs 1631 N (0.21) for the large one — the scored contrast, measured rather than argued.
- **Take the peak over the window where the structure still EXISTS.** An argmax over the whole
  run lands after collapse, when the "structure" is a scattered submerged debris field, and the
  ratio is then divided by the intact body's weight (or by a normal load clamped at ~0, which
  prints a ~1e12 drive/resist). Window the peak to `[t_touch, t_touch + impact_window]`, and
  guard the denominator: `N = max(W - Fz, eps)` with the ratio suppressed when `N` is clamped.

## Dry-stacked structures: bed friction BELOW block-block friction makes them slide, not crumble

For a mortarless stack that is supposed to be destroyed by a surge, the friction relationship
between the courses and the ground decides *which* failure you get, and only one of them matches
a "crumbles / breaks apart / debris disperses" prompt:
- `mu_bed < mu_block-block` → the base slips before the courses can shear, and the whole stack
  **translates as a rigid monolith**. In a block wall example at `mu_bed 0.35` vs `mu_bb 0.60` the wall slid
  0.22 m with a per-block displacement spread of 0.012 m and its top course still at its exact
  spawn z — a wall that moved, not a wall that failed.
- `mu_bed == mu_block-block` (both 0.60) with the same wave → 18/18 blocks displaced, spread
  0.202 m, a monotonic displacement gradient from 0.250 m at the base to 0.844 m at the top
  course, and top-course `dz = -0.256 m`. The stack came apart and came down.
So when a stacked structure "won't fail", raise the WAVE (head/volume), do not lubricate the
ground — lowering `mu_bed` buys motion of exactly the wrong kind.

## A displacement-count gate is satisfiable by pure translation — add a coherence check

`n_moved = count(|displacement| > d)` and `h_stand = highest block still near its spawn (x,y)`
both pass on a structure that slid away intact, because every block moved and none is near its
spawn footprint any more. Pair them with the four numbers that actually separate a slide from a
break-up, and read them before believing the gate:
displacement **std** across blocks (a slide is near-zero, ~0.01 m; a break-up is ~0.2 m),
**min vs max** displacement (a slide is uniform; a break-up grades with height),
the top course's **z at t_end vs its spawn z** (a slide keeps it, a collapse drops it), and the
x-spread of the moved blocks.

## You cannot detect fluid ARRIVAL with a marker-proximity probe at a coupled solid's face

`AddRigidBody(..., check_embedded=True)` deletes fluid inside the body **and out to its BCE
shell** (large blocks in a block wall example carried ~4458 BCE markers each). A "first fluid marker within
`eps` of the front face" test therefore sits inside a permanent exclusion zone and returns `nan`
forever, on a channel that is visibly wet across its full width. Two compounding traps:
- a band written as `abs(P[:,0] - face_x) <= eps` is **symmetric**, and the body occupies the
  downstream half — so the only thing that can ever trigger it is water *overtopping* the stack,
  which silently reports a "touch" time that is nothing of the kind;
- widening `eps` does not fix it until `eps > num_bce_layers * spacing`.
Define arrival from the **force onset** instead (first sample with total `Fx` above a small
absolute threshold, the SAME threshold for every structure so the comparison is arrival and not
wetted area). Force onset leads visible contact slightly, which is the correct sense for an
arrival witness. Keep the marker test only as a secondary, non-gating `t_wet` with its band
opened past the BCE shell.

## A moving BCE plate must be COMMENSURATE with the spacing, and must not overlap static BCE

Two independent failures of the same wavemaker plate, both diagnosed in a wave maker example.

**1. A plate thinner than an integer number of spacings under-resolves its own working face.**
`ChFsiFluidSystemSPH::CreatePointsBoxInterior` (`src/chrono_fsi/sph/ChFsiFluidSystemSPH.cpp:1972`)
lays `np = 1 + round(size/d0)` points per axis at `delta = size/(np-1)` — so a **0.06 m plate at
0.025 spacing (2.4 spacings) gets `np.x` = 3 and `delta_x` = 0.030 = 1.2 spacings**, i.e. only
`1/(0.030*0.025^2)` = 53,333 against the fluid's 64,000 markers/m³ = **83.3% of the correct
boundary number density normal to the face**. Under TAIT that under-reads boundary pressure, fluid
markers penetrate the face and are ejected at 9-33 m/s against a `max_velocity` of 3.0 — which then
seeds `derivVel is NAN` in `RhsCFD` (`SphForceWCSPH.cu:1865`) **stochastically**, roughly 1 run in 3,
because GPU reduction order decides which side of the knife-edge a step lands on. Byte-identical
scripts completed twice and died once. Size every moving BCE body to an **exact integer multiple of
`initial_spacing`** (0.06 -> 0.075 = 3 spacings fixed it; cost +0.23% runtime, peak marker speed
13.7 -> 5.1 in-window and 24.3 -> 21.4 full-run, and the wave was untouched: `H_meas` 0.1670 vs
0.1673, efficiency 0.657 vs 0.658).

Note the same `np/fill` rule also switches to a **filled** lattice when any `np <= 2*num_bce_layers`,
which is why a plate's marker count can jump far above a shell estimate — 3x40x25 = 3000 became
3x44x27 = 3564. Predict the count in closed form and **assert it at setup**; a miss means the built
geometry is not the specified one, and it is the cheapest possible detection of that.

**2. Do NOT seal a moving plate into the static wall/floor BCE to close its perimeter gap.**
Burying the plate 1.5 spacings inside the 3-layer wall bands (to remove the half-spacing annulus)
made things worse: it puts **two boundary populations at two different velocities inside one kernel
support** (static wall/floor BCE alongside plate BCE moving at 0.5 m/s within `2h`), which ADAMI
cannot extrapolate consistently, and it ejected markers laterally *through* the side walls. Staggering
by a half-integer to avoid coincident markers does not help — the defect is the velocity discontinuity,
not marker coincidence. Keep the annulus; fix the face lattice instead.

**3. Verify a floating body's BCE shell landed in the frame you think it did — but mask it in z.**
A `ChBodyAuxRef` whose COM is offset from the geometric centre has two plausible BCE placements
(REF frame vs COM frame) that differ by exactly that offset. Nothing errors if the wrong one is
used: `check_embedded` carves fluid from under a shell that is silently submerged, and every
draft, buoyancy and heave number comes out plausible and wrong. Assert it: mask the body's BCE
markers, print the count and z-range, and check the midpoint against the REF prediction with the
COM alternative named as the discriminator. `AddRigidBodyCylinderX` takes
`frame.GetRotMat().GetAxisX()` as the cylinder axis, so a vertical cylinder needs
`ChFramed(VNULL, QuatFromAngleY(-CH_PI_2))`; `CreateBCEFsiBody` builds from `GetFrameRefToAbs`
(`ChFsiFluidSystemSPH.cpp:1008`), i.e. the REF frame.

**The mask must be bounded in z**, not a bare radial test. In a fluid container example an `r <= R + 3*spacing`
mask with no z bound swept the container's 3-layer **floor** band under the footprint into the
"shell" — ~763 extra markers, an 0.875 m apparent extent against a 0.350 m cylinder, and a
midpoint dragged 0.26 m below the truth. The assert fired on a correct scene twice, costing two
iterations. Add `& (bce[:, 2] > 0.0)`: it is assumption-free about the frame question, since the
only static BCE under the footprint is the floor band (below 0) while both frame hypotheses put
the shell well above it.

**4. Never compare two independently-packed marker populations with exact equality.**
`Construct` does not lay a plain Cartesian lattice — in the fluid container example it produced 278,946 fluid markers
against a naive-grid 256,608 (+8.7%) — so two columns the same nominal size differ by ~1% even
when nothing is wrong. A "footprint column must equal an untouched reference column" check failed
on 1776 vs 1760, a 0.9% **surplus**, which is the opposite sign from the carving it existed to
catch. Give such a check a **signed** tolerance sized between the noise and the smallest real
failure, and print both terms plus the basis. Closed-form invariants stay exact: a BCE count from
`CreatePointsBoxInterior` (`np = 1 + round(size/s)`), a frame-midpoint discriminator, and
emptiness tests ("no fluid marker inside the cylinder") are all deterministic and must not be
loosened. The legitimate carve envelope is one spacing: `InsidePoint`
(`ChFsiProblemSPH.cpp:309`) inflates the geometry by `m_spacing` before pruning.

**4b. That same inflation silently eats the INITIAL FLUID CHARGE, and it is a build-time abort,
not a physics bug.** A charge
box inset one spacing from the vessel walls and seated flush on the vessel floor looks correct and
is wrong: `InsidePoint` inflates every rigid shape by `m_spacing` **and tests `<=`**, so the
charge's whole perimeter and its bottom layers fall inside the inflated wall/floor slabs and are
carved. In a dispenser example a `(0.124, 0.124, 0.045)` charge at `z = 0.087` lost **4042 of 28224** markers
and the script's own embedded-marker assert aborted the build before step 1. Size the charge
**two** spacings inside each wall and **two spacings above** the floor or any interior plate:
`(0.118, 0.118, 0.045)` at `z = 0.093` prunes exactly 0 and keeps the intended 25600.

**One spacing above is NOT clearance -- it is precisely the failing case .** This paragraph used to prescribe "one clear spacing above the
floor"; a charge bottom placed at exactly `plate_top + spacing` sits exactly ON the inflated
boundary, and because `InsidePoint` tests `<=` the entire bottom lattice plane is carved. An elevated fluid charge example
seated a glue charge at `z = 0.028` over mouth-plate bars topping out at `0.026` (spacing 0.002,
i.e. the letter of the old rule) and lost **240 of 14739** markers over the bars; `z = 0.030`
replays as 0 pruned. The inflation envelope is closed, so clearance must be strictly greater than
one spacing -- write two and stop reasoning about the boundary case.

Two independent contexts (codegen and the static pre-flight) rediscovered this from first
principles on the same run, which is the signal it belongs here rather than in a run report. The
cheap check is arithmetic and needs no `ChSystem`: replay `round(size/spacing) + 1` per axis over
the declared slabs and count survivors offline before you launch.

Corroborating tell when the plan itself is inconsistent: a contract whose `charge_v` and fluid
marker count do **not** describe its own `geometry_m` row has a stale geometry row — the derived
numbers are usually the surviving-correct half, so solve back from them rather than trusting the
dimensions.

Not mechanically lintable: deciding it requires resolving the plan's container slabs, the charge
box and `m_spacing` into a 3-D inflation test, which is a geometry solve rather than a grep. The
enforceable substitute is a **construction assert in the script** (`0 carved AND survivors ==
lattice`), which is what caught it here — keep that assert mandatory for any plan with an initial
charge inside a BCE vessel.

**5. Chrono's own diagnostics are lost when the process aborts.** `ChFsiSystem::DoStepDynamics`
(`ChFsiSystem.cpp:264`) runs `std::thread th(&AdvanceMBS, ...)` alongside `AdvanceCFD` and joins
at the end, so anything that throws out of `AdvanceCFD` unwinds past a still-joinable thread and
its destructor calls `std::terminate` — surfacing as `terminate called without an active
exception`, exit 134, with **no traceback and no solver message**. The message is not missing; it
was written to buffered C++ `std::cout`, which `abort()` never flushes. Python prints with
`flush=True` survive, which is why such a log looks like it stopped mid-setup. Before spending an
iteration guessing, unbuffer the C-level stdout (`ctypes` `setvbuf`; `std::cout` is tied to it via
`sync_with_stdio`) and add periodic in-loop probes to the **settle** pre-roll as well as the drive
loop — a silent settle is a black box exactly where these failures happen. `calcHashD` boundary
reports are device-side `printf` (flushed at kernel completion) and `CheckSPHParameters` writes to
unbuffered `cerr`, so the absence of either in a captured log rules them out.

## `GetBodies()` / `GetFsiInterface()` are NOT enumerable from Python

`ChFsiSystem::GetBodies()` is declared `-> std::vector<std::shared_ptr<FsiBody>> const&`, but SWIG
instantiates **no vector template at all** in `pychrono.fsi` (`dir(pychrono.fsi)` shows none, while
`pychrono.core` has `vector_ChBody`, `vector_ChLink`, …). It therefore hands back a bare
`SwigPyObject` and any iteration over it dies with:

```
TypeError: 'SwigPyObject' object is not iterable
```

`GetFsiInterface()` is unwrapped the same way (`ChFsiInterface` is not an exposed class), and
`ChFsiProblemSPH::AddRigidBody` returns **void**, so it cannot hand the `FsiBody` back either.
There is no enumerable route to an `FsiBody` handle on this build. Note `sysMBS.GetBodies()` is a
DIFFERENT call — `ChSystem::GetBodies` IS properly wrapped as `vector_ChBody` — so the failure looks
inconsistent until you notice which system you asked.

**What to do instead.** To prove the A2 accumulator split without a handle, use the INDEX VALUE as
the proof. `ChBody::AddAccumulator` (`ChBody.cpp:376`) is `idx = accumulators.size();
push_back(...); return idx;` — the returned index is fresh by construction AND its value is the
count that already existed. A body starts with zero and `ChFsiInterface::AddFsiBody`
(`ChFsiInterface.cpp:108`) creates exactly one, so after `AddRigidBody(...)` the thrust's index must
be exactly 1; anything else means the registration order is wrong. Assert that, and keep the
BEHAVIOURAL half too (net applied surge force outside the interface vs the commanded thrust), which
needs no index. `fp.GetNumBCE(body)` (`-> size_t`, same `m_fsi_bodies.at(body)` lookup
`GetFsiBodyForce` already uses) independently confirms the body really registered.

## Model-scale hull resistance is set by ARTIFICIAL viscosity, not hull form

At demo resolutions the SPH artificial viscosity dominates the physical one — `nu_art ~
alpha*Cs*d0/8` was ~4e-3 m2/s against `nu_phys` 1e-3 — putting the effective Reynolds number in the
single digits. A form-drag/Froude estimate of the thrust needed to move a hull is then wrong by
**one to two orders of magnitude**: a hull resistance example planned 7.0 N for 0.366 m/s and measured 0.0363 m/s, a
~50x resistance error, burning a full render iteration.

Do NOT try to predict this number. Measure it: put `thrust_n` (or the equivalent drive force) behind
a **calibration gate** from the start, take telemetry-only passes, and interpolate MEASURED points.
Also do not assume the creeping-flow law is uniform — the hull resistance example's four points gave an exponent of
0.65 across 7->52 N but ~1.04 across 25.1->52 N, because the lowest point sat in a startup regime.
Bracket the target from both sides before committing, and expect a too-large force to destabilize
the fluid outright (52 N drove peak marker speed to 301% of `max_velocity` and aborted the run).

Related: the BCE marker shell floats a hull SHALLOWER than its rigid geometry implies, and the lift
can be ~2x a precedent-scaled prediction (the hull resistance example measured ~0.055 m at spacing 0.030 where ~0.032 m
was predicted from a wave maker example). Set a draft band from a measured settle, not from the geometric draft.

## Two slabs meeting at an angle CANNOT satisfy both a min-separation and a max-seam gate

Diagnosed in an inclined flow example, where a horizontal crater floor met a 30 deg flank ramp at a
breached rim. Both slabs were 0.02 m thick with **vertical end faces**, and the plan asserted the
usual pair of clauses: inter-box BCE separation `>= 0.5*spacing` AND seam `<= 0.5*spacing`, so the
melt would run over a continuous surface.

The pair is **unsatisfiable by translation**, and the geometry says so before any solver runs. An
inclined slab's end face reaches further up-slope at its BOTTOM edge than at its top by
`thickness*tan(theta)` — here 0.02*tan(30) = 0.0115 m. So the ramp's lower lattice planes sit under
the floor slab while its top edge is still short of the lip: 74 markers interpenetrated at a minimum
pair distance of **0.001398 m = 0.14 spacings** against a 0.005 gate. Sliding the ramp down-slope far
enough to clear the overhang (0.0124 m) drove the seam from 0.004979 to **0.0174 m** — one gate is
bought with the other. The corner is degenerate, not merely misplaced: the ramp's top plane passed
0.000069 m under the lip, so the floor slab *had* to intersect it.

**The fix is to stop trying to make the seam and make an axis SEPARATING instead.** Lift the whole
upper assembly (floor, walls, charge) by more than `thickness*tan(theta)` so the pair separates in
z — the inclined flow example lifted 0.040 m, reaching a min distance of 0.004903 m with **zero** interpenetrating
markers over all 21 pairs, and extended the ramp up-slope so the falling column still lands on it
(0.013 m of cover). What you buy the clearance with is a free **overfall** at the lip: an extra
`sqrt(2*g*drop)` of entry speed (+0.887 m/s here, peak 1.5 -> 1.9, `dt` unchanged) and a visible
small cascade. For a vent, crater or spillway that is legitimate morphology; declare it as a
tradeoff rather than hiding it.

The alternatives are all worse and were rejected with reasons: trimming the floor's downhill extent
trades the overlap for a 1-spacing slot in a 4-spacing film; a box compound cannot chamfer; a
bridging slab has an inclined uphill end face of its own; `AddRigidBodyMesh` on a curved shell may
never finish (see the fast path).

Not mechanically lintable — deciding it needs the resolved slab lattices. **Rebuild every declared
box's interior lattice with `np = 1 + round(size/d0)` in numpy and KD-tree the pairwise minimum
BEFORE writing the script**; it is seconds of arithmetic against an iteration that aborts at the
assert right after `fp.Initialize()`.

## Size a scored DISTANCE from a measured front law, never from the analytic one

An inclined flow example's plan predicted the flow front at 0.955 m of slope length at t = 6 s from a
supply-corrected gravity-current model, and committed a 0.75 m scored gate against it. The run was
numerically clean — no divergence, zero leak, the requested viscous deceleration measured and
passing — and reached **0.629 m**. Least-squares fitting the run's own rows to `s^3 = c*(t-t0)` gave
`c = 0.0358` against the modelled `0.1467`: the delivery term was **4x optimistic**, because 36.6%
of the charge was still ponded in the crater against a predicted 11%. The gate was first reachable
near t = 11.8 s, so no repair inside the committed 6.0 s could have passed it.

The cube-law *form* was right (corroborated by the measured early/late ratio); only the supply
coefficient was wrong, and nothing but a run can measure it. So treat the first execution as the
CALIBRATION of the front law, and re-derive duration, viscosity and every pixel-space legibility
gate from the fitted coefficient. The inclined flow example's amendment took the pessimistic branch — halving mu was
credited as `c ∝ 1/nu` at fixed supply (0.0358 -> 0.0716) and the faster drain's additional up-to-1.6x
via `A^2` was deliberately NOT banked — which is what made the floor case (viscosity buys nothing)
still clear the gate at 0.753 m.

Two consequences worth copying:
- **A projected-pixel gate does not scale with the distance fix.** The same run measured 162 px
  against a 200 px gate; merely reaching 0.75 m would have given ~193 px, still failing. The
  measured pixel/metre calibration is the only trustworthy one — re-solve the camera pose against
  it in the same amendment, or spend a second iteration on it.
- **Halve `capture_hz` when you double the duration.** The inclined flow example went 6 -> 12 s at 62.5 -> 31.25 Hz,
  keeping 375 snapshots and therefore the SAME render cost, and moved the video from 0.48x to ~1.0x
  playback. Doubling the duration at a fixed capture rate silently doubles the render bill.

# fsi — per-scenario recipes

Part of the fsi skill. The `SKILL.md` core rules hold for **every** SPH scene; the recipes here
each apply to **one shape of scene**. Read only the one you are building — they are collected
here so the core rules stay short, not because they compose.

| Scenario | Read |
|---|---|
| A body falls into still water | §1 |
| Gentle bore, floating debris, "official water" | §2 |
| Fluid drives a flexible cable / plate | §3 |
| Waves, wave tank, sloshing under drive | §4 |
| A vehicle fords / wades through water | §5 |
| A basin drains through a hole, a vortex forms | §6 |
| A thick liquid is poured (syrup, honey, molasses, paint) | §7 |

---

## 1. Object drop into still water

`demo_FSI_ObjectDrop.py` is the authoritative recipe for a body entering water. **Fetch it through
`/rag` before hand-rolling one.** Five deltas
from the obvious hand-rolled version, each of which has cost an iteration:

- **`Construct(fsize, pos, BoxSide_ALL & ~BoxSide_Z_POS)` builds the fluid AND its walls in one
  call** — no separate `AddBoxContainer`, no one-spacing inset to get right.
- **Do NOT set `density_reinit_steps`.** The default is 2e8 (effectively never) and the demo
  leaves it there; the high-speed-impact block's value of 200 reinitializes constantly on a free
  surface.
- `AddRigidBody(body, geometry, True, True)` — `use_grid=True` IS the canonical choice.
- **A bare `ChBody` registered only with `AddRigidBodySphere` has no Bullet collision shape** and
  falls straight through the rigid floor. The demo hides this because its object floats
  (density 500). For a sinker, build the body with `ChBodyEasySphere(r, rho, True, True, mat)`.
- **The auto-computed domain does NOT include a body released above the fluid.** Omitting
  `SetComputationalDomain` (as the demo does) sized a domain to `z_max = 0.252` while the falling
  body started at `z = 0.525`. Any scene that drops a body from a height must set the AABB by
  hand, tall enough for the release height AND the splash.

### Ripples from a dropped body: a round pond, a low drop, a body the spacing resolves

Two things fail, in opposite directions. A small body in a wide pond moves the water less than
one marker spacing and the surface stays flat. A large body dropped from high into a small
basin is a splash in a tank: the ring meets the wall within a few frames and the rest is
sloshing. Nine solves of a stone dropped into a still pond:

| Spacing | Stone | Pond | Drop | Seen |
|---|---|---|---|---|
| 25 mm | 0.17 m | 1.8 m square | 0.55 m | flat: the water moved less than one spacing |
| 15 mm | 0.17 m | 1.2 m square | 0.70 m | a splash within 0.1 m of the stone, no ring |
| 15 mm | 0.11 m | 2.4 m square | | flat: the water moved 0.7 mm |
| 10 mm | 0.19 m | 0.80 m square | 0.50 m | a tank: the ring met the wall after 0.27 s, then sloshing |
| 10 mm | 0.19 m | 1.0 m square | | round for four frames, then one wave piled on the far bank |
| 10 mm | 0.19 m | 0.85 m square | 0.40 m | accepted, as a small pond |
| 14 mm | 0.19 m | 1.6 m round | 0.20 m | accepted: rings spread to the bank and stay round |

What the last row does, and the rejected ones do not:

- **A round pond.** A ring that meets a square wall comes back from the corners later than
  from the sides and stops being a ring.
- **A low drop**, 0.2 m, entering at 2 m/s: a crater and a ring instead of a crown and spray.
- **A body the spacing resolves**, 13 or more spacings across, about an eighth of the pond, in
  water deeper than the body is wide, so that it goes under and the ring is all that is left.
- **Time for the ring to cross.** In water of depth d the front moves at about sqrt(g d)
  (1.6 m/s at 0.25 m); let the run last until it has reached the bank.

These are the sizes of one request, not limits that were each tested: start from the last
row and change one thing at a time.

## 2. Raw-wrapper official-water path — gentle bore and floating debris

Preferred for CFD water. The standalone wrapper advances fluid ONLY when BOTH `SetStepSizeCFD(dt)`
AND `SetStepsizeMBD(dt)` are set (lowercase-s spelling — omitting the second freezes the co-sim;
migration detail in `baseline/pipeline/reference/pychrono_10_deltas.md`). With the full official
incantation (`/rag`: `demo_FSI_ObjectDrop.py`, `pyutest_FSI-SPH_multithread.py`) this path gives a
faster, sharper bore than `veh.CRMTerrain` water, and **floating debris rides it cleanly** (mixed
densities 400–850, body-body collision ON).

- **Official water params**: RK2, `d0_multiplier=1.2`, `artificial_viscosity=0.1` (the demos'
  0.03 is below the floor in SKILL.md core rules), `use_variable_time_step=True`,
  `use_delta_sph=True` + `delta_sph_coefficient=0.1`, XSPH eps 0.5, ADAMI, TAIT;
  `fluid_props.viscosity = 1.0`. **Pick by regime**: gentle bore / floaters = this block;
  high-speed wall impact = the stable block in `SKILL.md` (av 0.2, viscosity 30).
- **`d0_multiplier` is NEVER 1.0 in 3D — 1.2 is Chrono's own default and the floor.**
  `h = d0_multiplier * d0` and the cubic spline reaches `2h`, so 1.0 gives ~27 neighbours
  where 1.2 gives ~57. Below ~1.2 the BULK stays healthy and a small population ejects at
  the steepest pressure gradients — free-surface impact sites, jets landing on dry
  boundary — until `derivVel is NAN` aborts the run from `SphForceWCSPH.cu` `RhsCFD`.
  That signature (mean/p95 speed normal, `max_speed` an order of magnitude over the
  scene's free-fall ceiling, NaN late) is a KERNEL-SUPPORT diagnosis, not a timestep or
  `max_velocity` one. A fluid launch example burned two record runs on it; raising 1.0 -> 1.2 moved the
  abort 3.03 s -> 4.13 s and was the fix. Source: `ChFsiFluidSystemSPH.cpp:281` (`h`),
  struct default 1.2 at `.h:89` / `.cpp:478`, and the parameter manual's "Start with 1.2
  to 1.3". Keep `num_bce_layers >= 2 * d0_multiplier` (3 layers stay legal at 1.2), and
  stay under 1.5 to avoid the cubic-spline pairing warning. Cost: ~1.5-2x wall clock.
- **`max_velocity` is not a stability lever you can raise freely** — it is the sound-speed
  scale (`c = 10 * max_velocity`), so raising it raises the acoustic CFL
  `dt * 10 * max_velocity / spacing` toward its ~0.20 bound. In the fluid launch example, 4.1 -> 12 would
  have put the CFL at 0.40 and aborted SOONER. Size it just above the scene's fastest
  physically attainable speed and fix instability elsewhere.
- **`num_proximity_search_steps` already defaults to 1**, set in the `SPHParameters()`
  constructor (`ChFsiFluidSystemSPH.cpp:478`); the header's `default: 4` (`.h:110`) is
  stale. "Search every step" is never an available repair — it is already in force.
- **Put ejecta/seed diagnostics INSIDE the stepping loop and flush them.** A CUDA
  `derivVel is NAN` exits via SIGABRT, which runs no `atexit` handler, so every post-loop
  print, witness table and summary block is lost — the run you most need to diagnose is
  the one that tells you least. Per-frame telemetry rows survive; end-of-run analysis
  does not.
- **Hydrostatic init is not optional**:
  `RegisterParticlePropertiesCallback(fsi.DepthPressurePropertiesCallback(free_surface_z))`
  -- ABSOLUTE world z of the free surface, not a depth/column height (SKILL.md Core rules). The
  "floaters always catapult" result came from OMITTING it (plus av=0.12 and draft-seating).
  Floaters: `fp.AddRigidBody(body, geom, True, True)` BEFORE `Construct`, seated bottom exactly
  AT the surface.
- **Any moving rigid-FSI gate near boundary BCE erupts jets** (overlap OR slot-pinch). Release
  fluid by no-gate column collapse; a theatrical gate lift must run pre-`Initialize`, then
  `system.SetChTime(0.0)` or the co-sim clocks desync and both freeze.

## 3. Fluid-driven flexible structure — two-way is unstable, use one-way drag

Full two-way fluid↔flexible coupling (`AddFeaMesh` with a flexible cable / plate) NaN's on this
build (`calcHashD ... position is NaN`): a thin solid (3 mm shell / 1 cm cable) at 2 cm SPH spacing
under-resolves the BCE; thickening to resolve makes it rigid, finer spacing is too slow. The stable
pattern is a **separate FEA system + one-way drag** — the fluid drives the structure, the structure
does not feed back. Verified in `history/physics_fsi_flexible_plate` /
`history/physics_fsi_flexible_cable`:

- Run the FEA solid in its own **`ChSystemSMC`** — NOT the FSI's `sysMBS` (putting it there
  destabilises the FLUID too) — stepped independently at the proven ANCF setup: dt **2e-4**,
  Pardiso solver, `EULER_IMPLICIT_LINEARIZED`.
- Couple one-way in Python: each outer step, read fluid positions + velocities and apply a gentle
  clipped drag `F = clip(K * mean_local_fluid_vel, ±FMAX)` to the free FEA nodes via
  `node.SetForce`.
- Use the proven-**stiff** FEA config: shell `E=1e8`, thickness 1 cm, `AlphaDamp 0.20`; cable
  `E=1e7`. Soft values (e.g. shell E=1.5e6 / 3 mm) invert → `NormHE -nan` / blow up.

**Reflect the one-way limitation in prompts and claims** — the structure genuinely does not
disturb the flow.

## 4. Waves — `ChFsiProblemWavetank` is UNUSABLE from Python

`fsi.ChFsiProblemWavetank.ConstructWaveTank(...)` and `SetProfile(...)` both fail with a
`TypeError`: cross-module SWIG cannot pass a core `ChFunction` / profile as the `shared_ptr` they
expect, and this holds even for a built-in `ChFunctionPoly23`. The library's purpose-built wave
flume, with its `WaveTankRampBeach` profile and piston wavemaker, is therefore off the table.

To make waves, use a plain Cartesian tank and sinusoidally oscillate the **horizontal gravity** (a
"shake table"): `fp.SetGravitationalAcceleration(chrono.ChVector3d(gx(t), 0, -9.81))` each step →
traveling / sloshing waves.

**A rigid FSI body is a poor watertight boundary for fast flow.** Its BCE is laid on the body's own
lattice, and a run-up sheet at 1.4 m/s finds the gaps. Five constructions leaked before one held:
`check_embedded=True` (so the water block is *carved* around the solid, letting a beach toe be
genuinely submerged) plus `num_bce_layers = 8`.

## 5. Vehicle wade — wrap the loop in a blow-up early-stop probe

A diverging vehicle-in-SPH-water sim (explicit RK2 scheme) does **not** self-abort. It spins
forever spewing `velocity is NAN` / `sum_mW=0` and floods the disk with error log.

Every wade loop must probe the fluid positions every ~0.2 s of sim time and break on non-finite
values OR `max|pos| > 1e4` — the garbage is often finite-but-huge (e.g. -3.6e19), so a bare
`isfinite` test misses it. With the probe, a divergence stops in seconds.

Full ford recipe — geometry, stability knobs, retry loop: `reference/vehicle_ford.md`.

---

## 6. A drain or plughole that forms a vortex

A basin draining through a hole shows a vortex only if the water already turns: the
outflow concentrates whatever rotation is there (a draining bathtub keeps the swirl left
by filling it). Start the water turning slowly as a whole, with a particle-properties
callback that sets each marker's starting velocity as well as its hydrostatic pressure
(verified: the Python subclass is called and `v0` is applied):

```python
class Swirl(fsi.ParticlePropertiesCallback):
    def __init__(self):
        super().__init__()
    def set(self, sysSPH, pos):
        self.rho0, self.mu0 = 1000.0, 1e-3
        self.p0 = 1000.0 * 9.81 * (surface_z - pos.z)     # hydrostatic, as DepthPressure does
        r = (pos.x - drain_x, pos.y - drain_y)
        self.v0 = chrono.ChVector3d(-omega * r[1], omega * r[0], 0.0)   # omega 0.5 to 1.5 rad/s
swirl = Swirl()                       # keep a reference: the solver calls it at Initialize
problem.RegisterParticlePropertiesCallback(swirl)
```

Make the drain several spacings across (an orifice must clear about two spacings of BCE
on every side, `boundary_lessons.md`), the water at least eight spacings deep, and leave
`density_reinit_steps` at its default: a drain run that reinitialised density every 200
steps crashed three launches in a row. Draw the water with `surface='volume'` so the
funnel over the hole and the outflow under it are drawn; the height field shows only the
dip. Film from above at a slant, close enough that the funnel is a good part of the picture.

## 7. A thick liquid poured onto something (syrup, honey, molasses, paint)

The stream must read as one slow, unbroken rope that piles and spreads. Pour from a
spout a few centimetres above the target, so the free thread is short: a thread falling
tens of centimetres thins below a marker spacing and breaks into drops (`SKILL.md`, a
continuous free liquid thread). Use LAMINAR viscosity, which is the only branch that reads
`props.viscosity`, and size the step from it: an explicit viscous step must stay under
`0.125 * h**2 * rho / mu`. If the real viscosity (molasses 5 to 10 Pa s) makes that step
unaffordable, lower it to what the budget allows, check that the pile still spreads slowly
over the length of the video, and say so. Register it with
`rec.fluid(problem, 'molasses', colour, cache_particles=True, surface='volume', opaque=True)`:
a dark amber, glossy, opaque rope and pool. Drawn as a clear height field it is a scatter
of brown grains.

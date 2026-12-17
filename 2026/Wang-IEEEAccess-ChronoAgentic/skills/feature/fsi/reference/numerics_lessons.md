# Numerics Lessons

Read the sections linked from the skill entry point when relevant to the scene.
Bare skill-relative paths below retain their meaning relative to the skill directory.

### Stable SPH parameters (high-speed wall impact)

```python
sph = fsi.SPHParameters()
sph.integration_scheme = fsi.IntegrationScheme_RK2
sph.num_bce_layers = 3
sph.initial_spacing = initial_spacing
sph.max_velocity = 10.0
sph.shifting_method = fsi.ShiftingMethod_XSPH; sph.shifting_xsph_eps = 0.5
sph.artificial_viscosity = 0.2
sph.eos_type = fsi.EosType_TAIT
sph.density_reinit_steps = 200
sph.use_delta_sph = True; sph.delta_sph_coefficient = 0.1
sph.boundary_method = fsi.BoundaryMethod_ADAMI
sph.viscosity_method = fsi.ViscosityMethod_ARTIFICIAL_UNILATERAL
sph.use_variable_time_step = True     # every SPH scene (SKILL.md core rules)
```
Step ceiling `5e-5`, `meta = 20*step`. ~25k particles for a 0.6 m column at spacing 0.02;
~40k for a 0.95 m column. A **taller water column** must raise the tank height AND the
`SetComputationalDomain` z-extent so the splash / far-wall run-up isn't clipped.
**`num_bce_layers` = 3 with `AddBoxContainer`** — 5 corrupts its marker buffer (spike v25,
2026-07-15); the dam_breach iterations ran 4 without corruption, but 3 is the default
whenever the container is in play.

### HARD RULE: `sph.initial_spacing` must be set, and must equal the problem's spacing

`SPHParameters.initial_spacing` **defaults to 0.01** and is NOT taken from
`ChFsiProblemCartesian(spacing, sysMBS)`. The kernel support radius is sized from the
parameter, while the markers are laid out on the problem's grid, so a mismatch makes the
density sum inconsistent — and the failure is a hard CUDA abort on the first step, with no
hint at the cause:

```
CUDA failure in .../SphFluidDynamics.cu:683 Message: A particle density is NaN
[calcHashD] index 9067 (15.412963 44.516109 23.054220) out of max boundary ...
terminate called without an active exception
```

At spacing 0.003 against the 0.01 default this killed the run instantly; adding the one line
fixed it outright. Set it every time, right next to the spacing:

```python
spacing = 0.003
fp = fsi.ChFsiProblemCartesian(spacing, sysMBS)
...
sph.initial_spacing = spacing            # MUST match — the default 0.01 NaNs the density
sph.num_bce_layers = 4                   # canonical for a Construct-built container
```

**A spacing near 0.01 hides the bug.** A dam break at spacing 0.015 ran to completion with
`initial_spacing` left at the default and produced plausible-looking output — the mismatch was
small enough not to diverge, which means it silently ran with the wrong kernel support. Do not
take "it ran" as evidence the parameter is set.

### `viscosity_method` is not interchangeable — CFD rejects BILATERAL at `Initialize()`

`ViscosityMethod_ARTIFICIAL_BILATERAL` is the **granular** setting (see
`reference/rigid_bodies.md`). Passing it to a `SetCfdSPH` problem is a hard error, thrown
late — the whole scene builds, then `Initialize()` raises:

```
RuntimeError: Viscosity type ARTIFICIAL_BILATERAL not supported for CFD.
              Use ARTIFICIAL_UNILATERAL or LAMINAR.
```

Water (`SetCfdSPH`) → `ARTIFICIAL_UNILATERAL` (or `LAMINAR`). Granular (`SetElasticSPH`) →
`ARTIFICIAL_BILATERAL`. The error message names the fix, so this costs a run, not an
iteration — but it costs one every time the parameter block is copied across regimes.

### `props.viscosity` is IGNORED under `ARTIFICIAL_UNILATERAL` — only LAMINAR reads it

The two admissible CFD settings are not two flavours of the same thing:

| `viscosity_method`       | what sets the shear stress                        | `props.viscosity` used? |
|--------------------------|---------------------------------------------------|-------------------------|
| `ARTIFICIAL_UNILATERAL`  | `sph.artificial_viscosity` × sound speed × spacing | **No**                  |
| `LAMINAR`                | the physical `props.viscosity`                     | Yes                     |

Verified directly: on a stirred container under `ARTIFICIAL_UNILATERAL`, changing
`props.viscosity` from **2.0 to 0.005 Pa·s** left the run **bit-for-bit identical**.

Consequences, both of which have bitten:

- **A viscous-fluid scene built on the artificial branch is silently a water scene.** Anything
  that must show a thick fluid — lava, honey, paint, magma, syrup — must use `LAMINAR`,
  or the viscosity in the source is decoration.
- **The knob that damps a swirl or a shear layer is `artificial_viscosity`, not `props.viscosity`.**
  Artificial viscosity is a real diffusivity, roughly `ν ≈ α·c·h/8`, and `c ≈ 10 × max_velocity`.
  A stirred vortex decayed with time constant `R²/(π²ν) ≈ 1.3 s` at `α = 0.06` — the imposed swirl
  collapsed from 0.164 to 0.018 m/s inside a 3.4 s shot. Two levers, and they multiply: halving
  `max_velocity` buys the same as halving `α`. Size `max_velocity` from the **fastest thing that
  actually moves** (a paddle tip), not from a stationary wall's radius.

Under `LAMINAR` the time step is bound by the **viscous** CFL, `dt < 0.125 h²/ν` with `ν = μ/ρ`,
not the acoustic one. For a 250 Pa·s melt at `h = 0.01 m` that is `1.4e-4` — *larger* than the
`3e-5` the water demos use, so copying their step wastes a factor of three.

### `max_velocity` is the artificial SOUND SPEED — scale it with the scene, never copy it

`max_velocity` sets `c_s ~ 10 * max_velocity`, and the explicit schemes are acoustically
CFL-limited at roughly `dt <~ 0.2 * spacing / c_s`. So a value copied from a coarser demo
SIGABRTs the moment you refine the spacing — with no NaN in the Python probe first, because
the C++ solver aborts between probe calls (`terminate called without an active exception`).
The canonical demo computes it from the scene: `demo_FSI_ObjectDrop.py` sets
`max_velocity = 4.538` under the comment *"Compute max velocity as root of 2*g*h"*.

| | spacing | max_velocity | c_s | dt | `dt·c_s/spacing` |
|---|---|---|---|---|---|
| official object-drop | 0.025 | 4.538 | ~45 | 1e-4 | **0.18** ok |
| refined body-drop, copied `max_velocity` | 0.012 | 10-12 (copied) | ~120 | 5e-5 | **0.50** SIGABRT |
| same scene, `max_velocity` re-derived | 0.012 | 1.35·√(2gh)=3.54 | ~35 | 5e-5 | **0.15** ok |

So: **`max_velocity = 1.2-1.4 × the fastest speed the scene actually produces**
(√(2gh) for a drop, the bore front speed for a dam break) — not the 10-12 above, which is
only valid at spacing 0.03. Verify the ratio `dt * 10 * max_velocity / spacing <~ 0.2`.

Two corollaries, both from driven (stirred / paddled) fluid scenes:

- **The abort can strike MID-RUN, not only on the first step**, when a *driven* speed grows
  past what the sound speed was sized for: raising the stir rate ω from 12 to 14 rad/s (with
  `max_velocity` re-derived from the new paddle tip speed) still aborted minutes in, twice.
  The pairing that survives is an empirical property of the whole scene, not just of the CFL
  ratio at t = 0 — treat the working (spacing, c_s, drive) triple as load-bearing. If an OPEN
  calibration gate requires a drive sweep, use a new controller-owned iteration
  with the approved parameter and SAME simulation time; close the gate before acceptance.
- **The log is EMPTY when it happens.** SIGABRT kills Python with no atexit flush, so the
  buffered stdout of the whole run is lost and `regen.log` holds one line —
  `terminate called without an active exception` — and nothing else. An empty log + that line
  IS the diagnosis (CUDA assert), not a Python error to hunt for; a stale
  `render_params.json` from a previous run can complete the illusion that the render phase
  crashed when the loop never finished.

## `density_reinit_steps` NEVER rewrites density — it is a diagnostic only

`calcRho_kernel` (`SphForceWCSPH.cu:618`) guards its overwrite with `density_reinit == 0`,
and the call site (`:549`) passes a counter that equals `density_reinit_steps` at the
trigger, then resets and immediately increments. **For any positive setting the density is
never rewritten, not even once.** Do not commit it as a stability measure or write a
"raise it / never disable it" ladder rung — both directions are no-ops.

What it DOES do is run the neighbour sum and its unconditional out-of-bounds printf, and
that printf is genuinely valuable: `(calcRho_kernel)density marker N, sum_mW=0.000000,
sum_W=0.000000` is what identifies a zero-neighbour marker, which the kernel reports
because it sums only fluid neighbours and skips self. Keep it set (200) **for the early
warning alone**, and expect ~1 log line per reinit.

## An audit tolerance FINER than the float32 readback error cries wolf

A BCE/footprint census that classifies markers with a 1e-9 m tolerance will silently drop
the extreme rows: the position readback is float32 unless `CHRONO_SPH_USE_DOUBLE` is on,
and float32(0.032) is off by 1.52e-9. A leaf drainage example spent a review cycle on a `[FLOOR]` audit
reporting 211*79 instead of 211*81 markers per layer, on a shell that was complete — the
total confirmed it (68283 - blade 10530 - rails 6480 = 51273 = 3 x 17091). Use a tolerance
coarser than the representation error at your coordinates (1e-6 m is safe), or classify in
spacings.


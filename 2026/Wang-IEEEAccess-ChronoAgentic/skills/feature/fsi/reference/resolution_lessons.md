# Resolution Lessons

Read the sections linked from the skill entry point when relevant to the scene.
Bare skill-relative paths below retain their meaning relative to the skill directory.

## A PLUNGING BREAKER (curl + overturn) is NOT reachable at lane resolution

Measured on one test machine over five configurations; the requested breaking-wave
behavior could not be validated. If a prompt scores "the wave curls and breaks", say so in the plan up front and
size expectations accordingly — do not spend iterations chasing it.

- **Classify the regime with the right criterion.** Iribarren / surf-similarity is calibrated
  for *periodic* waves. For a solitary or long wave on a plane slope use Grilli–Svendsen–
  Subramanya `S0 = 1.521·s/sqrt(H0/h0)` — plunging band 0.025–0.30, **no break above 0.37**.
  A 1:4 slope with `H0/h0 = 0.33` gives `S0 = 0.66`: no break, and it retrodicts an observed
  surging tongue exactly. **Steepening the beach RAISES `S0` and makes a break less likely** —
  the intuition is backwards. Flatten instead.
- **Getting the regime right is not sufficient.** Runs at `S0 = 0.122–0.212` (all mid-band)
  still produced no overturn. The slope response is **non-monotonic**, peaking near `s = 0.07`,
  and never exceeded 1.5 of the 2 marker-spacings an overhang test needs.
- **Resolution is the binding constraint.** A plunging jet is roughly `0.1·H_b` thick. With
  `H_b ≈ 0.07–0.10 m` at `spacing = 0.006–0.008` the jet is **0.87–1.23 markers** — it cannot
  exist. Four markers across it needs `spacing ≤ 0.0025 m` ≈ **9M markers**, an order of
  magnitude beyond a normal lane budget. Nor can the wave simply be made bigger: `H0/h0` is
  capped near the **0.78 solitary limit**, and 0.77 was already reached.
- **Instrument overturning DIRECTLY, never via `u_crest/c`.** A `u/c` witness certified a
  break that did not exist, because `c` differenced from a crest `x` binned at 0.02 m can only
  take multiples of ~0.4 m/s and snapped to its smallest non-zero quantum inside a 9.5 mm
  swash tongue. Use: height bands of 2 spacings, `x_front(z)` = the *k*-th largest x per band
  (never the furthest), overhang `O = max_j[x_front(z_j) − min_{i<j} x_front(z_i)]`, and require
  `O ≥ 2 spacings` for ≥ 3 consecutive frames — the free surface literally multivalued in x.
  Anchor the bands at the water's shoreward edge, **not** at `bed_top`: on a sloping bed a
  band truncated by the rising bed ends further seaward than the one above it, a purely
  geometric false overhang worth up to `band_h/s` (0.072 m measured on a single-valued hump).
- **Guard the crest tracker against the swash.** Once the wave collapses, an unguarded tracker
  follows the run-up tongue and reports a 12 mm film on high sand as a 98 mm "crest". Gate the
  wave region on thickness ≥ 4 spacings AND elevation > `0.15·H0` AND `x ≤` the instantaneous
  shoreline, and close the search after 5 consecutive frames with no qualifying bin.
- **Report every speed with its resolution**, and treat `O` as a measured **lower bound**.
- Standards about *run-up* and *spreading on sand* are comfortably reachable; only the
  overturn is not. A whitewater peak seconds away from the peak-overhang frame is evidence
  the spray comes from the swash collapse, not from a break.

## A CONTINUOUS FREE LIQUID THREAD is NOT sustainable at lane resolution

Measured on one test machine over five executions; acceptance required a revised
contract that disclosed the limitation. PyChrono SPH has **no surface
tension model**, so a falling column thinner than ~4 marker spacings has nothing to resist
capillary break-up and disintegrates into parcels. Plan for the drip, not the thread.

- **The failure looks like the prompt.** "Honey drips" rendered as discrete blobs three runs
  running, and a VLM called it "a granular-style mound". That is an under-resolution artifact,
  not surface-tension physics — say which one you are claiming, because the honest limitation
  is the OPPOSITE of the intuitive one: this solver delivers dripping naturally and a sustained
  thread is what it cannot do. A plan that promises "no discrete drops, but a continuous strand"
  has it exactly backwards.
- **Continuity, not viscosity, sets the thickness.** A free stream thins as it accelerates:
  `A = q/sqrt(2g·H)`, so `d ∝ q^0.5·H^-0.25`. Fall height is a near-useless lever (a 4x shorter
  drop buys 1.4x). Flux is the only strong one, and `d ∝ q^0.5` means **4x the flux for 2x the
  thread**.
- **Finer spacing is a trap when the gate is absolute.** Halving `initial_spacing` costs ~8x
  markers and ~11x wall clock and buys *spacings*, not metres — it leaves the same physical
  millimetres of liquid. If the witness bound is an absolute diameter, refinement cannot pass it.
  Scale the SCENE instead: at fixed spacing `d/spacing ∝ L^1.75`.
- **A bowl drains as a DECAYING film, never at constant q.** Measured `q ~ t^-1.74`, with 58%
  of the charge gone by `t = 0.5 s`. Three successive contracts assumed a constant analytic
  (Nusselt) flux and each ran **3–6x optimistic**, which is what made every strand prediction
  wrong. Fit the decay to a real CSV and anchor witnesses on that; a constant-q build-time
  prediction the run's own data disproves must not be printed at all.
- **Do the volume arithmetic BEFORE the GPU.** A resolved 4-marker column sustained across a
  gated window needs a specific volume of liquid: here `3.27e-5 m^3` against a `2.72e-5 m^3`
  charge — more honey than existed. Unreachability of that kind is arithmetic, not an
  experiment, and it is worth an hour of anyone's plan time to check.
- **Score the phases separately.** A pour is a short connected phase then a drip phase. One
  witness spanning both fails on physics it was never entitled to demand. Window the strand
  witness on the connected phase, and give the drip phase its own event-counting witness
  (`find_peaks` on per-frame arrivals with an explicit height/prominence/separation, and state
  which term is which — "depth" and "2x median" are ambiguous and cost a round trip here).

**A witness that cannot vary is not evidence.** `d_eq = 0.0` returned on a degenerate frame and
then medianed over ALL frames pinned that witness to exactly 0.0 whenever fewer than half the
frames filled — it read FAIL identically across three runs while the physics measurably improved,
and it hid the fact that a real 2.25 mm strand existed. Median over QUALIFYING frames only and
report an explicit insufficient-sample branch; never let a sentinel enter a statistic. This is
not mechanically greppable (any `np.median` over a masked series is legitimate), so it is a
review question: for every witness, ask what value it would take if the run were perfect, and
what it would take if the run were empty. If those are the same number, the witness is broken.

Corollary for windows: never derive a scoring window from the same series being scored — a run
that connects briefly then gets a short window and a *higher* score. Anchor windows on committed
event times, and print the run's own first/last qualifying frame beside the result as a drift check.

## A CRM/elastic-SPH plug does NOT hold itself in a straight tube

`SetElasticSPH(ElasticMaterialProperties)` binds `cohesion_coeff`, `mu_fric_s`, `mu_I0` and a
`rheology_model`, and it is the only yield-like liquid path reachable from Python (the C++
Herschel-Bulkley branch is not bound, and `ARTIFICIAL_BILATERAL` is mandatory on CRM and
rejected by `SetCfdSPH`). It is NOT a way to make a paste sit still in an inverted container.
A viscous outflow example measured this across three solves: efflux onset was **identical to five decimals** at
`mu_fric_s` 0.35 and 0.45, and a 5x rise in `cohesion_coeff` (20 -> 102 Pa) moved it 5 ms.
Janssen/Coulomb wall relief predicted 0.87-0.96; the measurement backed out 0.25-0.29.
The reason is structural, and it generalises: `mu*p` needs confining pressure, and a body that
has left static equilibrium carries none — the instant the plug yields it is in free fall, its
internal stress relaxes, and the frictional term goes with it. Only the pressure-INDEPENDENT
cohesion intercept survives, and in a straight tube it must bridge the full bore (a ~9 mm
cohesive length against a 46 mm bore at 102 Pa) to hold anything. A hold needs the hold length
scale and the discharge length scale DECOUPLED — a wide reservoir over a narrow neck — not a
stiffer material. Before planning a "it stays put, then it flows" scenario on SPH, decide
whether the geometry can arch; if it cannot, the quiet phase is a transit delay and must be
disclosed as one.
Two costs come with the medium even when it is right: the step is bound by the ELASTIC P-wave
`sqrt(E(1-nu)/(rho(1+nu)(1-2nu)))`, not by an acoustic or viscous limit, and the field renders
granular at the kernel width a liquid tolerates (`reference/rendering.md`).

## A SHALLOW POOL (< ~5 spacings deep) has NO boundary-free interior — plan around it

Measured on one test machine over eleven iterations; the scored settling window
was never reached. A pan-sized pool
at 4 mm spacing settles to ~4 spacings deep, so with 3 BCE layers **every fluid marker is
within kernel support of a boundary**. There is no bulk interior to damp a disturbance,
and a perturbation seeded at a wall BCE amplifies instead of dissipating.

- **The signature is exponential, and it is seeded at the wall, not in the bulk.** The
  terminal run went `max_speed` 1.44 → 36.91 m/s in 0.075 s (e-fold **31 ms**), with 61 of
  115 rogue markers *inside the scored pool*. Density excursions are DOWNSTREAM of that
  velocity loop, not a separate event: Tait at Cs=50 gives +1405 kPa at rho/rho0 1.269 and
  −311 kPa at 0.648, bracketing the 623 kPa kinetic equivalent of the peak speed. A report
  that treats the density abort as the defect is chasing the symptom.
- **The sound-speed lever does not cover this.** All three EOS-blowup deaths ran Cs=50;
  the one Cs=25 run survived LONGEST and died identically. Raising Cs stiffens the EOS but
  raises `B = rho0·Cs²/7` (81,696 → 326,786 Pa at 25 → 50), so a collapsed marker's
  pressure response gets *more* violent. It buys Mach headroom and sharpens this mode.
- **Size the pool before committing the scenario.** Want a settled layer that survives
  seconds of levelling? Require **≥ 8–10 spacings of depth**, or accept that the run is a
  transient (impact + spread) and scope the objectives to what completes. Refining spacing
  to buy depth costs ~16× wall clock per simulated second — and levelling needs *more*
  simulated seconds, so the two multiply.
- **Do not read "loss is falling" as convergence.** This run's containment improved
  4.81% → 0.90% and W4 rose above its floor, while permanent loss was climbing at
  **6.1%/s** at the abort. A witness sampled from a diverging quantity looks like a pass.
  Check the tail slope, not the last value.

## A parcel LEAVES A TIP by DRAINING, not by pinching — size the fall against the drain

There is no surface tension, so a parcel at the end of a tilted blade does not neck and
release: it runs off progressively. The detach metric therefore latches on the retained
TAIL while the head is already falling, and the scored fall span is bounded by

    fall_span_max = T_ballistic - T_drain25

A leaf drainage example lost two solves to this. From a 0.070 m tip the drain took ~0.097 s against
0.107 s of ballistic time, so `t_impact - t_detach` measured 0.034 s against a 0.080 s
band — no compact airborne interval could exist at that geometry, at any tuning. Raising
the tip to 0.200 m only moved it to 0.062 s, because the parcel had also been made
deeper. What worked was raising the tip AND shortening the parcel along-slope until the
whole parcel was airborne for 59-71 % of the fall (it was 30 % when the run failed).

Plan the geometry from that ratio, not from the fall height. Quote
`T_fall / T_drain25` in the plan and require it well above 2.

## The drain speed does NOT scale with film depth — along-slope EXTENT is the lever

The natural guess, `v_drain ∝ h_film²` (viscous film flow), is FALSE in this regime and
a leaf drainage example burned a solve on it: the amendment predicted 0.18-0.50 m/s from a doubled film
depth and the run measured 0.119 m/s, against 0.126 m/s at HALF the depth — a 6 % change
for a 2x depth change.

Two measurements, both at 30 deg and spacing 0.0008:

| L_slope   | film depth | T_drain25 | v_drain   |
|-----------|------------|-----------|-----------|
| 0.00924 m | 0.0064 m   | 0.073 s   | 0.126 m/s |
| 0.01478 m | 0.0120 m   | 0.124 s   | 0.119 m/s |

So `T_drain25 = L_slope / v_drain` with `v_drain ~ 0.12 m/s` independent of depth, and
`L_slope = along-slope extent / cos(tilt)`. Shorten the parcel along the slope to shorten
the drain; making it thicker buys nothing. Do not claim a `sin(tilt)` scaling either —
`v_drain` has only ever been measured at 30 deg here, and inventing that scaling is the
same error again.

## A settled film under ONE marker layer deep LEAKS THROUGH THE FLOOR — and no BC can stop it

Once a deposit thins below about one spacing, its markers penetrate the boundary and end
pinned at the domain wall, with the fluid marker COUNT never dropping — so every
count-based guard stays silent while 10-13 % of the parcel is under the floor.

A leaf drainage example measured a 0.71-spacing terminal film against a 2.4-spacing kernel support
(h = 1.2 d0): no wall boundary condition can be posed in a film that thin. It is a
resolution limit, not a bug. Halving toward `spacing` 0.0006 only reaches 0.95 spacings
at ~3.2x the markers.

Plan around it: gate the escaped fraction over the SPLASH window only, and check WHEN the
first escape occurs. In the leaf drainage example the first crossing was at t=0.350 s against t_impact
0.276 s, so every scored channel — the whole on-leaf phase, all 43 flight samples, the
impact itself — was leak-free, and the spreading objective recomputed on pre-leak samples
still passed (rg_y 3.446, rg_xy 1.690 against a 1.50 bound). That evidence is what makes
the diagnostic dispositionable instead of fatal. Two independent bounds are worth having:
the deposit ended 10 % LARGER than the full-volume prediction despite losing 13.6 % of its
markers.

A tempting wrong turn: fluid-vs-floor LATTICE PHASE. The leaf drainage example found that the only run
which leaked was the only one a half spacing out of phase (62.5 vs 30.0 and 57.0
spacings), fixed the phase to 62.000 exactly — and the leak was unchanged. Correlation
over three runs is not a cause. If you test it, pre-register the falsifier and print the
realized phase as a measured number so the negative result is unambiguous.


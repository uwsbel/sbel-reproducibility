# Contact: granular

Read when: Granular discharge/containment, faceted vessels, settled-bed solvers, panelled/pre-fractured shells or shape-validation probes.

These detailed cases retain the original measured recipes. Their numeric examples
are not permission to change user-owned plan values. Relative `reference/` paths
refer to `skills/feature/contact/`. Current repo and entrypoint hard rules take
precedence over historical examples.

## A gravity-fed granular vessel empties only if THREE conditions hold at once

A granular dispenser example ("salt is sprinkled onto a table") burned two full record runs — 2.5 h and 19 min of
solve — on a dispenser that would not discharge, and the second failure looked exactly like the
first while having a different cause. Discrete rigid grains under gravity are not a fluid: an
aperture that a continuum model drains, a pile of frictional polyhedra arrests.

**Failure 1 — the dead zone.** A flat cap with small apertures is funnel-flow geometry. Only the
grains directly over an aperture are mobile; the rest sit on the cap and never reach it.
Measured: 418 of 1210 grains left, `n_below_cap` flat from t=1.0 s to t=2.5 s. This is *why* a
real salt shaker is shaken. Fix: converging faces steep enough to shed, judged on the **corner
valley**, not the face — the valley of two 60° faces inclines at only 50.8°, so it is the binding
path. Require `tan(theta_corner) / mu_wall >= 2`.

**Failure 2 — the arch.** The funnel fixed the dead zone (the grains over the orifice did leave)
and discharge got *worse*, 57 of 490, because the repair never moved the controlling parameter
and total open area actually fell. An orifice clogs on the grain's **circumscribed** span, not its
nominal edge: a 3 mm cube spans `d_eq = sqrt(3) * edge = 5.2 mm`, so a 16 mm orifice is
`D/d_eq = 3.08`, deep inside the clogging regime, while the cube-edge ratio flatters it at 5.33.
Gate arching on `d_eq` and require `D/d_eq >= 5.5`; the run that finally emptied 512/512 had 5.77.

**Measure `D` where the grain centres can go, not on the drawing.** The orifice a grain sees is
narrowed on every side by the wall's sphere-swept thickness and the collision envelope:
`D_free = 2 * (R_neck - swept - envelope)`, and its ratio to the grain diameter is what arches.
An hourglass with an 8.5 mm neck radius, 4 mm grains, 1.5 mm swept and 0.8 mm envelope had
`D_free/d = 3.1`, not the 4.25 its drawing gave: the stream stopped after 0.4 s and the bulb
never drained. The launch of the same scene that drained had `D_free/d = 5.8` (9 mm neck,
2.4 mm grains, 1.5 mm swept, 0.5 mm envelope).

Beverloo (`W = C*rho_bulk*sqrt(g)*(D - k*d)^2.5`) predicts the RATE through an OPEN aperture. It
says nothing about whether material reaches the aperture or whether the aperture stays open, so
it cannot falsify either failure — do not treat a Beverloo drain time as evidence the vessel
drains.

**The scene-scale consequence, worth stating at plan time.** These two conditions squeeze from
opposite sides: an aperture small enough to *meter* a small charge over seconds is inside the
clogging regime, and one wide enough not to clog empties that charge almost at once. The
discharge duration is set by the charge, roughly `N ∝ T`, so a longer stream costs bodies and
solve time — 0.6 s of stream needed ~5x the grains and ~1 h of solve. Either commit the short
burst and buy legibility with fast capture and slow playback (the granular dispenser example shipped at 120 Hz capture,
30 fps assembly), or commit the larger charge; do not try to buy a long stream with a narrow
orifice.

## A pile is a CONE only when the charge can fill a cone over the floor it lands on

Grains that land on a floor wider than their cone spread into a layer a grain or two deep:
nothing in the solver makes them heap. Size the charge and the floor together, at plan time:

    N = phi * pi * R_floor**3 * tan(theta) / 3 / (4/3 * pi * r_grain**3)

with `phi` about 0.6 (random packing), `theta` the angle of repose (30 deg for sand) and
`R_floor` the radius of the floor under the stream. A sphere holds a slope only with rolling
friction: `SetRollingFriction` and `SetSpinningFriction` of about `r_grain / 4` on the grain
material (0.0003 for 1.2 mm grains) held 30 deg without freezing the flow.

The hourglass that heaped had a 30 mm floor and 1500 grains of 1.2 mm, which is that formula.
The same glass with a 65 mm flat floor and 3000 grains, twice the charge, spread into a
2-3 mm layer: a 65 mm floor needs about seven times as many grains for its cone. A real
hourglass bulb narrows to its ends, so narrow the floor rather than adding grains; every
grain costs solve time.

## A faceted vessel leaks by PLATE THICKNESS, not by grain speed

A granular vessel example spent five authoritative iterations — roughly 15 h of solve — failing one
witness: grains left a *closed* hourglass. The leak was never flow-driven. Ninety-one
of 117 escapes happened after the vessel was empty, from a bed at rest.

**The mechanism.** A curved wall built from N flat boxes is a wall a sphere can cross.
Bullet resolves sphere-vs-box against the *closest face*; once a centre sinks past the
plate's mid-plane, the closest face flips and the contact pushes the grain out the far
side. The cliff is at `t_plate/2 + r_p`, so it is set by the PLATE, and the escape
signature is a `min_perp_clear` that tracks plate thickness rather than grain size or
impact speed:

| plate | flip cliff | measured worst penetration | escapes |
|---|---|---|---|
| 0.003 | −0.0065 | −0.00313 | 22 |
| 0.010 | −0.0065 † | −0.01322 | 117–503 |
| 0.030 | −0.0175 | −0.00339 | **0** |

† the 10 mm case is the trap below, not the cliff.

**Thickening the plate is not automatically safer — it opened the leak 23×.** Plates
end on the cap plane, and the plate's sloping end face plus the cap bound a wedge whose
entrance height is `t_wall_coll * sin(tilt)`. At 3 mm that entrance is 1.4 mm and no
grain fits; at 10 mm it is 4.6 mm and a 3 mm grain walks straight through into the open
shelf beyond. Extend the collision plate along its slant at the RIM end only, so it
terminates *inside* the cap (`entrance = t*sin(tilt) − ext*cos(tilt) ≤ 0`); never extend
the waist end, which would narrow the orifice the discharge witnesses measure.

**A thickening has FOUR coupled terms.** Thickness, rim extension, frustum seam
half-width, waist seam half-width. The seal requirement is set by the plate's OUTER
face, so it grows with thickness *and* with the extension — an eyeballed bump cannot
cover a 3× thickening (the granular vessel example tripled the plate and raised the width factor
1.25 → 1.45; the frustum needed 1.90 and the waist 3.30). Re-SOLVE all four against the
build assert's own arithmetic in the same edit; leave one behind and the run dies at
build time, which is the cheap outcome.

**Grain size relative to wall thickness is the real lever, and coarsening is legitimate.**
Solver penetration is roughly fixed in ABSOLUTE metres, so containment is governed by
`r_p / t_plate`, not by the grain alone. The granular vessel example closed at zero escapes only when the
grain went 3 mm → 5 mm and the plate 10 mm → 30 mm. If a granular vessel leaks and the
geometry is provably sound, coarsen the discretisation before spending on `time_step` —
it is cheaper in wall clock too (contact count falls steeply: 4 h 50 m → 13 min here).

## APGD is not a free upgrade over PSOR for a dense settled bed

Chrono's solver guide calls PSOR *"low precision, convergence might stall"* and APGD
*"very good convergence"*, and a settled granular bed carrying a mean 0.64 m/s where it
should creep at ~0.01 m/s reads exactly like an unconverged complementarity solve. That
inference was WRONG here, and it cost 4 h 47 m: APGD at the same 300 iterations left the
bed NOISIER (settled mean 0.9496 m/s, peak 2.88, versus PSOR's 0.6367 / 1.7453) and more
than doubled the leak, while running ~3× slower per step. PSOR at 300 was restored and
is what shipped.

Two rules from that:
- **Change one thing.** APGD and `max_penetration_recovery_speed` (0.20 → 0.60) moved in
  the SAME edit, and a higher recovery speed injects exactly the energy that was
  observed. The confound was never separated — do not let a solver swap ride along with a
  contact-parameter change, or the run cannot tell you which one you learned about.
- **Commit the falsifier with the hypothesis.** The amendment that chose APGD also added a
  settled-bed quiescence witness (mean/p95 of max speed over held grains inside the final
  window), and replayed it against the previous run so it was known to FAIL there before
  it was used in anger. That witness is what made a 4 h 47 m run decidable at t=2.0
  instead of t=4.0.

## A build assert that back-projects with its own arithmetic is a TAUTOLOGY

The vessel carried an "inner face lies on the design cone" assert that had reported
`3.5e-18 m` deviation across three leaking iterations. It compared
`(mid_r + a*cos t) − a*cos t` against `r_wall(mid_z − a*sin t + a*sin t)` — i.e. `mid_r`
against `mid_r` — for ANY thickness, ANY sign, ANY chamber. It could not fail, and its
passing was read as evidence the geometry was sound.

Assert against the shapes the engine actually holds, not against the arithmetic that
placed them: walk `GetShapeInstance()` for half-lengths and frames, then probe the design
boundary two ways — every point one grain radius outboard must be inside solid material,
and no solid may intrude into the cavity. Prove the probe can fail by running it against
the known-bad geometry before trusting a pass (a granular vessel example's probe returns 5 unbacked
samples on the leaking build and 3840 on the retired thin cap). A depth ladder of several
rungs generalises it; add a radial run at any place where a plate meets a cap, because a
normal-direction ladder cannot see a wedge that opens tangentially.

## A pre-fractured shell built at CONSTANT panel width self-intersects at its small radius

A vase, cup or bottle broken into panels is a ring of boxes wrapped around a tapered
profile. Sizing each panel's width from the segment's MEAN radius is the obvious
choice and it is wrong: a box of constant half-width `w/2` spans a fixed chord, but
the frustum arc it must fit inside narrows toward the small-radius end, so the box
crosses into its neighbour there. A measured shell build had
**29 overlapping OBB pairs at t=0, worst -6.56 mm**, on a build whose every literal
looked reasonable. SMC penalty contact turned that into a detonation on step 0: all
27 welds broke at t=5e-5 s, energy reached 1.42x `E_0` before the first CSV sample,
and the fragments ended 0.895 m *below* the floor slab, still falling.

Two independent causes, both fixed by identities, not by shrinking a fudge gap:

- **Cross-column.** Size the half-width from the smallest radius the *trimmed* box
  actually reaches, never the mean:
  `half_w = rho_min*tan(dtheta/2) - gap/cos(dtheta/2)`.
- **Row boundary.** A tilt change of `dtilt` between stacked rows closes the inner
  corners by `~(t/2)*tan(dtilt/2)`. At a 34 deg tilt change and 5 mm wall that is
  1.5 mm against a 0.8 mm gap. Trim each joint by `(t/2)*tan(dtilt/2) + margin`.

**Prove it before you run.** An exact 15-axis OBB separating-axis test over every
pair is pure build-time arithmetic — no `ChSystem`, no solve. A shell fracture example ran it over
all 378 pairs and got a minimum separation of 9.30e-4 m with zero pairs under the
bound; that check costs milliseconds and it is the only thing standing between a
plausible-looking literal table and a 6-minute detonated solve. Make it a hard build
stop that prints the offending pairs, and gate every other contingency behind it —
tuning `sigma_break`, the step, or the young modulus against a self-intersecting
build tunes noise. Related: "A butted row of collision bodies kicks at every seam".


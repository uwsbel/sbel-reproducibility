# Contact: rolling

Read when: Rolling or spinning round bodies, wheel/rail contact, stopping or ideal rolling/energy objectives.

These detailed cases retain the original measured recipes. Their numeric examples
are not permission to change user-owned plan values. Relative `reference/` paths
refer to `skills/feature/contact/`. Current repo and entrypoint hard rules take
precedence over historical examples.

### Sliding friction alone NEVER stops a round body — set rolling AND spinning friction

`SetFriction` resists *sliding*. A disc, ball, coin or wheel that has tipped onto its rim
converts the push into rotation instead and rolls forever: a 2 mm coin dropped flat tipped up
and was still rolling at `time_end` with friction 0.7. Any scene that must show "comes to rest",
"settles" or "stops" and whose subject is round needs all three:

```python
mat.SetFriction(0.6)                                    # sliding
mat.SetRollingFriction(0.005)                           # rolling — WITHOUT this a disc never stops
mat.SetSpinningFriction(0.005)                          # spinning about the contact normal
```

Both coefficients are in **metres** (a torque arm), not dimensionless like sliding friction, so
they scale with the body; size them with the closed form in the next section.

### Rolling and spinning friction are lengths (m): a rolling sphere decelerates at `(5/7)*g*mu_r/r`

The contact resists rolling with a torque `mu_r * N`, so a textbook rolling-resistance
coefficient `Crr` corresponds to `mu_r = Crr * r` for a body of radius `r`. A solid sphere
rolling on a level NSC surface then decelerates at `(5/7)*g*mu_r/r`. Measured on two marble runs
(r = 0.015 m, PyChrono 10, NSC): `mu_r = 0.00021` gave 0.0981 m/s² (predicted 0.0981) and
`mu_r = 0.002` gave 0.94 m/s² (predicted 0.934).

Entering a dimensionless `Crr` directly as `mu_r` multiplies the deceleration by `(5/7)/r`
relative to the `Crr*g` estimate: 0.002 on that marble stopped it about 48 times faster than
planned, and four code-side fixes (spinning friction, solver, envelope, initial spin) changed
nothing. When a plan states a dimensionless rolling coefficient, convert it with the radius and
say so in the report. Still confirm the stopping distance against the run's own data.

### A rolling CYLINDER wheel on a box road chatters — give the wheel a SPHERE collision proxy at R

A wheel modelled as a `ChBodyEasyCylinder` rolling on a box slab does not make one steady contact
patch. Bullet's cylinder-vs-box manifold carries up to four rim points and it drops to **zero**
points for whole steps. Contact-count histogram over 1 s of a straight, level, ideal-rolling
bicycle:

```
{0: 100, 1: 25, 2: 34, 3: 73, 4: 222, 5: 44, 6: 80, 7: 367, 8: 3056}
```

100 steps with both tyres momentarily airborne. The chatter is not cosmetic — it injected
0.786 m/s of slip against a 1e-3 bound, 618-768 N·m spikes into a roll constraint budgeted at
1 N·m, an 11 mm ride-height excursion, 0.87° of pitch and a 1.6 % speed loss on a run whose whole
claim was constant velocity. It reads exactly like a solver or friction problem and is neither.

**The ladder of solver knobs does not fix it.** Measured on the same 1 s probe, speed loss at
t = 1 s: baseline −0.597 %, envelope 5e-4 −0.623 %, PSOR 400 −0.534 %, dt 5e-4 −0.565 %,
APGD 400 −0.489 %. Every one leaves slip ≥ 0.43 m/s.

**The fix is the collision primitive, not the solver.** Keep the cylinder VISUAL, the mass, the
hoop inertia, the bearing and the initial pure-rolling state; make the wheel's collision shape a
**sphere of the same radius at the axle**. For an upright wheel rolling straight the sphere touches
the road at exactly the cylinder's contact-line centre, so the modelled contact geometry is
unchanged — and one sphere-vs-box manifold is a single stable point. Same probe after the swap:
slip 1.1e-6, ride height 1.1e-6 m, roll reaction 0.013 N·m, distance within 4 mm of the closed form.
(This is a straight-line/upright approximation: a leaning or steering wheel needs its real shape.)

### NSC penetration recovery ripples the normal load — and REFINING dt makes it worse

A body resting at a steady micro-penetration has its normal force modulated by NSC's
Baumgarte-style recovery term, which scales like `gap/dt`. The visible symptom is an isolated
one- or two-step spike mid-clip in a reaction or constraint reading, on a run that is otherwise
perfect — and the instinct to "halve the time step" makes it **worse**, because the ripple grows
as `gap/dt²`.

Measured (mean |M| in a balance constraint): **0.838 @ dt 1e-3 → 2.868 @ 5e-4 → 11.167
@ 2.5e-4**, with 1985 steps over bound at the finest step. The spike lands at the *same* time
under PSOR 400, PSOR 2000, BB 2000 and ADMM (solver only scales it), envelope changes make it
worse, and capping recovery at 0.05 or 1e-3 changes nothing to the last digit because neither
binds. `sys.SetMaxPenetrationRecoverySpeed(0.0)` removes the term: max |M| 26.994 → 1.930.

**It is a contact-stabilisation setting, not physics** — the unilateral constraint still forbids
further approach, so nothing sinks through. Size it against what it costs: here the tyres settled
0.84 mm into the road over 6 s, a fifth of the collision envelope and 0.03 px on screen, and a
ride-height witness gated exactly that. Do NOT reach for it to hide a *steady* offset — a steady
constraint load is a real modelling error (that same run had one, from a collision sphere centred
on the axle rather than at the leaned disc's contact point).

## A long rail/beam as ONE collision box ejects a rolling wheel in ~3 steps

A straight running surface is the natural thing to build as a single long box, and on
Bullet it is the one shape that will not survive a rolling contact. A wheel rail example laid each
170 m rail as one `ChBodyEasyBox`: the box narrow phase returned edge normals at ~60 deg
with a stale +0.020 m distance, the wheelset was ejected within three steps, and every
solved telemetry channel came back **NaN for all 250 captured frames** while the run's
own analytic prediction column stayed clean — an all-NaN CSV next to one healthy column
is the signature, and it costs a full iteration to re-derive.

Build the running surface as **butt-jointed segments** (the wheel rail example used 68 x 2.5 m per
rail) and assert every segment top is **bit-identical** — `len(set(b.GetPos().z for b in
rails)) == 1`, no rounding — because a 1 mm step under one wheel is a real bump the solve
will correctly show. Place the segment seams so no wheelset starts on one. The same run
proved seams are NOT a dissipation source once the tops agree: frames with zero seam
crossings carried ~87 % of a speed loss while 2-3-crossing frames gained speed, and the
correlation with the 2.5 m seam period was R = 0.273 (p = 0.074).

## A SPHERE tread proxy manufactures rolling resistance the plan swore was zero

Swapping a cylinder tread for two spheres is the standard fix for a cylinder-vs-box
manifold, and it buys the slip witness at the cost of a **new, invisible energy sink**.
A wheel rail example solved the wheelset's own rotational equation `I*dw/dt = -R*F_t - d*N` on two
committed datasets and located the sink exactly: the sphere-box narrow phase placed the
normal force **0.947 mm ahead of the wheel centre**, an emergent rolling-resistance
coefficient of **2.06e-3** — inside the very 0.001-0.002 band the plan had declared it was
idealising to zero. The consist decelerated at a dead-straight -0.0216 m/s^2 and failed its
trajectory-RMS gate by 11x on a track with zero rolling friction, zero spinning friction,
zero restitution and no medium.

Diagnose it by **fitting the offset, not by guessing**: `d = -(I*dw/dt + R*F_t)/N`. A
constant-velocity or energy-conservation claim on a rolling contact should **score that
offset in-run** as its own witness (the wheel rail example's contract gates `mu_roll_eff < 5e-4`), so the
artefact is a printed number instead of an inference from a failing trajectory. Shrinking
the envelope/margin and the step helps but is **strongly sublinear** — a 74x reduction in
the `envelope*dt` product bought only 4.08x of slip — so budget for a residual rather than
expecting a knob to reach zero.

## A max-over-clip slip bound measures CHATTER, not the rolling condition

`max|v_x - w_y*R| < 1e-3` reads like the definition of pure rolling and is the wrong
witness for a unilateral rigid contact: single-frame contact re-acquisition spikes set the
maximum (a wheel rail example measured r = 0.731 against the vertical-position channel), so the bound
scores solver chatter and no knob reaches it — including in a run that had already been
ACCEPTED at 1.88e-3. Score the population instead, in three parts:

- **median** over all wheelsets and frames — the systematic witness, and the one a
  spin-sign or spin-magnitude error actually moves (the wheel rail example gates 1e-4, **10x tighter**
  than the max-bound it replaced, and measured 5.30e-6);
- **clip max** as an explicit re-acquisition ceiling, re-derived per contact realisation —
  a ceiling measured off a sphere proxy must never be inherited by a cylinder build;
- the **consequence**, gated independently (speed change, trajectory RMS).

Take the median over the true per-wheelset population, not over a per-frame max already
reduced in the CSV: the wheel rail example's replay from per-frame maxima read 2.36e-5 against a native
population median of 5.30e-6, a 4.5x conservative bias. `sorted(x)[len(x)//2]` on an
even-length sample is the upper median, not the midpoint.


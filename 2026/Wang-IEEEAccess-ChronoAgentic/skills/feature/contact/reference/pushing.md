# Contact: pushing

Read when: Spring comparisons, pusher-induced rocking/tipping, linked/actuated contact pairs or custom penalty forces.

These detailed cases retain the original measured recipes. Their numeric examples
are not permission to change user-owned plan values. Relative `reference/` paths
refer to `skills/feature/contact/`. Current repo and entrypoint hard rules take
precedence over historical examples.

### A step-applied force overshoots ~2× — damp to ζ ≥ 0.5 before comparing springs

A force switched on between one step and the next is a step input, and an undamped
second-order system answers a step with **twice** the static deflection. At ζ = 0.08 the
overshoot drove a `ChLinkTSDA` flat against its own free length and read as a crushed coil
rather than a compressed one. For any scene comparing two springs, set
the SAME ζ on both so the comparison stays about stiffness:

```python
spring.SetDampingCoefficient(1.0 * math.sqrt(k * m))    # zeta = 0.5
```

## A flat pusher face cancels the very moment it applies

Pushing a body above its COM to tip it? The PUSHER's own contact geometry can silently
defeat you, and the failure is **force-independent** — no push speed fixes it, so it
can waste a calibration campaign before anyone suspects the pusher.

Per unit contact normal force, about the pushed body's COM:

```
driving arm    = h_push - com_z                       # what tips it
resisting arm  = mu_pair * d_edge + band_half_height  # what stops it
```

- `mu_pair * d_edge` — a body starting to pitch drags its pushed face UPWARD across the
  pusher, so friction there pulls it back DOWN, at the lever arm of the contact's
  distance from the tilt axis.
- `band_half_height` — a FLAT-on-FLAT contact spans a band and transmits a couple. A
  line contact (cylinder/roller) has `band_half = 0`; a point contact likewise.

A table pushing example pushed a 41 kg table on a 0.038 m flat band at pair friction 0.18: resisting
0.0910 m vs driving 0.089876 m, a **-1.2 % margin**, and the table rocked 0.0005 deg at
every speed tried. Fix: a ROLLER pusher with its own low-friction material (0.05, which
owns the pair by the minimum rule) → 0.020 m resisting, a 4.5x margin.

**Assert the ratio at build time** whenever a scenario tips/rocks something by pushing it:
`(h_push - com_z) >= 3 * (mu_pair * d_edge + band_half)`.

## Above a friction threshold a pushed body TRIPS instead of rocking

A body shoved at height `h` on a floor of friction `mu`, with half-base `b`, does not
tip under a steady push unless `mu * h > b`. But the interesting failure is the
opposite one — a rock that will not COME BACK.

While the base is still sliding, floor friction acts at the contact BELOW the COM and
applies a forward-pitching moment that fights gravity's restoring moment:

```
pump = mu * N * (b sin(phi) + com_z cos(phi))     restoring = M g r sin(theta_c - phi)
```

They cross at an angle `phi*`. **Below `phi*` the rock returns; above it, while the base
still slides, the net torque destabilises and the body trips all the way over** — its
translational KE, not the shove's angular impulse, drives the topple. Waiting for the
slide to stop is not an escape: the base typically slides far longer than the rock lasts.

Consequences to check before tuning the pusher:
- The quasi-static energy barrier `E = M g r (cos(theta_c - phi) - cos theta_c)` **does
  not predict this outcome**. That run toppled at 6.07 J against a 34.1 J barrier.
- `phi*` falls fast with friction: at `com_z` 0.641/`b` 0.340 it was 5.16 deg at mu 0.42,
  8.65 at 0.35, 11.24 at 0.30, 13.90 at 0.25. A target rock angle above `phi*` is
  **unreachable at that friction by any shove**, and the fix is the FLOOR, not the push.
- `phi*` is itself an over-estimate of the measured ceiling — treat it as an upper bound
  and bracket the real cliff by measurement (a toppling pass is a valid measurement that
  caps the bracket, not a failed run).

## One body pair, ONE authority — a lock on a live contact pair costs kilonewtons

A rigid link (`ChLinkMateFix`, `ChLinkLockSpherical`, …) between two bodies that
are ALSO a live NSC contact pair is a redundant constraint, and it is redundant
worst exactly where you want it: with the two surfaces set exactly touching, the
solver fights the unilateral contact against the bilateral lock every step.

An archery example held an 8 g nocking point against an arrow tail with a spherical grip while
the same pair still collided. Median actuator load stayed a believable 146 N, but
q90 was 2549 N and the peak 72.9 kN, and the one-signed work integral came to 936 J
against a 30.7 J design (`∫F·v` = 936.41 J vs `∫|F·v|` = 936.51 J — one-signed, so
not cancelling ripple). Masking the pair (`DisallowCollisionsWith` / a family mask
set ONCE at construction, never toggled mid-run) removed it.

The same defect has a quieter form: a **position-driven** body resting exactly
tangent on a fixed collidable, both faces at the same height and therefore inside
the default 0.002 m envelope from t=0. In the archery example that shelf injected two unlogged
impulses during a 20 ms power stroke, pitched the projectile, and added +4.83 m/s of
launch elevation that carried it clean off the end of the terrain — with no contact
force logged for the driven body to explain it.

Rules:
- One authority per pair at any instant. If a link holds it, the pair must not collide.
- A rest/support surface under a position-driven body gets real CLEARANCE (the archery example
  used 4 mm against a 2 mm envelope), not tangency.
- Log the contact force of every body whose trajectory you score. A force path you
  cannot see in the CSV is one you will attribute to the wrong element.

## A penalty force armed on the SIGN of a projection needs a DISTANCE gate

A custom one-sided pusher of the form `F = max(0, k·overlap + c·d(overlap)/dt)` with
`overlap = -((p_a - p_b)·û)` is a statement about an ANGLE, not a distance. Once the
two bodies are far apart, `û` only has to rotate past 90° for the projection to flip
sign, and the "overlap" becomes the whole separation.

An archery example shipped this ungated. The projectile landed 23 m downrange and pitched over;
the projection cosine walked 0.824 -> -0.004, `overlap` flipped at t=1.4330, and
`k·overlap` re-armed a force that climbed 0 -> 5.4e3 -> **2.89e7 N between two bodies
23 m apart**, tearing the whole mechanism apart on camera 0.05 s after a shot that
had passed every scored objective.

Gate it BOTH ways: identically zero beyond a proximity radius a few times the seated
gap, AND latched permanently off at the event that ends the interaction (the same
scheduled step that removes the actuator/grip). Verified under load, the gate showed
`d_nock` reaching -31.68 m with `F_push` still exactly 0.0000 N.

**Also write the witness that can catch it.** A trend test on `|omega|` cannot: this
pusher acts along `û` at a point whose moment arm about the COM is collinear with `û`,
so the cross product is identically zero and the runaway is purely translational. Put
the falsifier on the force channel itself or on `|v|`.


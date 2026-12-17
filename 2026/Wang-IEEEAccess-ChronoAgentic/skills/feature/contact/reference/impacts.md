# Contact: impacts

Read when: Release from rest, rebound height/speed, restitution or impact-energy witnesses.

These detailed cases retain the original measured recipes. Their numeric examples
are not permission to change user-owned plan values. Relative `reference/` paths
refer to `skills/feature/contact/`. Current repo and entrypoint hard rules take
precedence over historical examples.

### The recovery default EJECTS a body you placed at rest — check any "from rest" release

The same recovery term has a second, louder failure mode: `max_penetration_recovery_speed`
defaults to **0.6 m/s** (`src/chrono/physics/ChSystem.cpp`), and it is a *speed*, not a
correction budget. A body you seated in initial contact — the usual way to stage a
"released from rest" prompt — is launched at up to that speed on **step one**, before the
scene has taken a single meaningful step.

Measured (a 0.24 m cube seated flat on a hill crest): `cube_speed` = **0.5052 m/s
at t = 0.0005 s**, then decaying at exactly 9.81 m/s² for 50 ms — the unmistakable signature
of a body in free flight, not one resting on a slope. It was invisible in the video and
survived a whole iteration disguised as three unrelated symptoms: a spurious "settling
chatter" that polluted a landing detector, a micro-hop in a *second* body, and a
zero-speed objective that was quietly false. Setting `sys.SetMaxPenetrationRecoverySpeed(0.02)`
removed all three at once.

**Rules.** Any plan whose prompt says *from rest*, *released*, *dropped from zero speed* or
*motionless* must (a) cap recovery — 0.02 m/s is a good default for a scene at human scale —
and (b) carry a witness that reads BOTH bodies' speeds at the first sampled step, not at
t = 0 where the initial condition is true by construction. A hill contact example's `W8 zero_start`
(≤ 0.05 m/s at t = 0.01 s) is the pattern. Note the getter does not exist on the 10.0
Python build, so the value cannot be asserted back — the witness is the only proof.

Do not confuse this with [NSC penetration recovery ripples the normal load](rolling.md#nsc-penetration-recovery-ripples-the-normal-load--and-refining-dt-makes-it-worse): that one is about a *steady* resting load
and is fixed by the same knob for a different reason. Both are contact stabilisation, never
physics.

### NSC never bounces, or rebounds at exactly the recovery speed — set `SetMinBounceSpeed`

The bounce branch has a second gate, `e*|v_n| > min_bounce_speed` (`ChContactNSC.cpp:132,229`).
Chrono 10.0.0 never initialises that member (`ChContactContainerNSC.cpp:23`, `.h:145`), although
`ChSystemNSC.h:49-53` documents a 0.15 m/s default, so the gate is arbitrary. Symptom: the
post-impact normal speed equals `max_penetration_recovery_speed` (0.6 m/s default,
`ChSystem.cpp:59`, or your `SetMaxPenetrationRecoverySpeed` value), whatever the approach speed
or declared restitution. Remedy: call `sys.SetMinBounceSpeed(v)` on the `ChSystemNSC` before
stepping; 0.15 m/s restores the documented default. Use a smaller value (0.01 m/s verified in a
ball–wall scene) only when a scored rebound is slower; too low a value lets resting contacts
micro-bounce. Python cannot read the value back, so keep the delivered-restitution witness below.
In the verified case a simultaneous `SetTimestepperType(EULER_IMPLICIT_LINEARIZED)` was a no-op
(already the default, `ChSystem.cpp:83`; same-type return at `:440`).

### NSC delivers only PART of the restitution you declare — measure the bounce, never the setter

Chrono's NSC Newton branch applies the restitution term only when
`norm_dist + e * v_rel_n * h < 0` (`ChContactNSC.cpp:212`). Writing `r = gap / (|v| * h)` for
the gap remaining at the last pre-contact step:

```
e_delivered = e_declared * r     when e_declared <  r
e_delivered = e_declared         when e_declared >= r
```

A cliff drop example verified this end to end — declared 0.1 / 0.2 / 0.4 delivered 0.05 / 0.10 / 0.20,
identity above `r ≈ 0.50` — and the mapping predicted two independent full-scene runs to five
significant figures. It is **not** dt-dependent noise you can step your way out of: when the
plan phase-locks the fall by solving `2H/g` to an exact number, the discrete root
`n* = 1/h − 1/2` is half-integral at *every* timestep, so `r = 1/2` always. That reads exactly
like a solver bug and is not one.

So, for any plan that gates a bounce height, a coefficient of restitution, or a rebound speed:
**measure the delivered restitution from the trajectory and gate on the measurement, never on
the declaration**; declare well clear of `e_declared = r`, where the mapping is discontinuous;
and do not try to escape it by nudging the drop height — `r` lives on `[0, 1)` and wraps to
≈ 0.

## Restitution composes as min(cr_a, cr_b) — one laggard re-pins the whole scene

`ChContactMaterial.h:163`. An asphalt `cr = 0.01` pinned `beta = 0.826`, near its theoretical
maximum, on every pair it touched. When a scenario needs a realistic restitution, set it on
**every** material in the load path (in a compliant contact example: ball, road patch, seam slabs, AND the rigid
tire, reachable via `ChRigidTire.GetContactMaterial()` after `Initialize()`), and add a
build-time witness that reads the **delivered** `min()` back off the material objects. Nothing
else fails loudly if one material is missed — the run just quietly gets its energy pump back.

## An NSC contact is REPORTED before its impulse lands

Reading a collision outcome on the step the contact first appears measures nothing.
NSC reports a pair as soon as the gap enters the collision envelope — at a 2 mm
envelope and a 2.8 m/s approach that is ~3 steps before the normal impulse is
actually applied — so `v_after` sampled on that step is still the approach velocity
plus one step of gravity. A wind driven rolling example lost an iteration to this: all 47 impacts printed
`implied e n/a`, and every `dKE` came out equal to `m*g*|v_z|*dt` (largest 0.004348 J
against a hand-computed 0.00432 J), which left the scored restitution/energy evidence
for a "contacts look physically realistic" objective completely empty while the
trajectory itself was correct — the CSV held the real bounce at
`v_z -2.8103 -> +0.8608`, e ~ 0.31.

The fix is a WINDOW, not a sample: open it on the contact-gain step and close it at
separation (first `v_z >= 0`, or a bounded step cap), recording v_z in and out, both
energies, the span, and the work done over the window. Re-stating the same repair
recovered 43 windows and 17-22 implied restitutions where the old form gave zero.

Two consequences worth carrying:
- **An implied `e > 1` is not automatically injection.** A multi-contact lumpy cage
  can rebound faster than it arrived by trading SPIN for translation. Gate the ENERGY
  invariant (total KE across the window, net of gravity and any field work), not `e`.
  In the wind driven rolling example the worst `e` was 2.83 while total mechanical energy fell and the max
  per-frame excess was +0.0067 J against a 0.02 J tolerance.
- **A mean over raw rebound speeds is not an estimator of the configured
  restitution**, so it cannot carry a "material A bounces less than material B"
  ordering claim. Assert the ordering on the configured composites you read back at
  build time; keep the implied values as a diagnostic with no ordering claim.

Not added to `lint_simulation.py`: the defect is *when in the step* a value is read,
which is control flow rather than a greppable call signature — the same
`GetPos_dt()`/`GetPosDt()` line is correct inside a window and wrong on the gain step.


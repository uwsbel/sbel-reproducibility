# Task-specific rigid-body edge cases

Deep reference for `skills/baseline/bodies/SKILL.md`. Read only for
torque-free/high-speed rotation, inclined box ramps, or very small bodies.

### Free-spinning bodies: the gyroscopic term is `SetUseGyroTorque`, and 2π rad/s is a real ceiling

Two defaults that decide whether torque-free rotation (tumbling, precession, nutation, the
intermediate-axis instability) is simulated at all. Both verified on `pychrono10` (10.0),
`dzhanibekov_effect`, 2026-08-10.

**1. The method is `SetUseGyroTorque(bool)` / `IsUsingGyroTorque()` — NOT
`SetUseGyroscopicTorque`.** The longer spelling raises `AttributeError` (Python helpfully
suggests the right one). It defaults to `True`, so ordinary scenes need no call; write it
explicitly in any demo whose *subject* is gyroscopic, because the term IS the phenomenon —
with it off, a body spun about its intermediate principal axis rotates uniformly forever and
nothing tumbles.

**2. `GetMaxAngVel()` defaults to `2π` ≈ 6.283 rad/s.** That is roughly one revolution per
second — well inside the range a "fast spin" demo asks for, and a tumbling body's `|ω|`
redistributes across its axes mid-event and transiently exceeds its nominal spin (a 6.0 rad/s
spin peaked at components of 5.72 and 4.79 rad/s on two *other* axes simultaneously). The clamp
only applies when `SetLimitSpeed(True)` is set, but do not rely on inheriting that: raise the
ceiling explicitly on any high-spin body.

```python
b.SetUseGyroTorque(True)        # the gyroscopic term — the whole effect for torque-free tumbling
b.SetMaxAngVel(1e6)             # lift the default 2*pi rad/s ceiling; |w| rises above the nominal spin mid-tumble
b.SetAngVelLocal(w_local)       # body-frame spin — set AFTER SetRot, which it is resolved through
```

`SetAngVelLocal` / `GetAngVelLocal` express ω in the body's OWN frame, which is the frame the
Euler equations live in — read the flip signature (a sign reversal of the intermediate-axis
component) there, never in the world frame.

### Inclined ramps: `QuatFromAngleAxis(θ, ŷ)` tilts the opposite way to the one you mean

Rotating about **+y** takes `x̂ → (cos θ, 0, −sin θ)`. So passing a **positive** rise angle
tilts the body's local +x **downward**, and passing a downhill (negative) angle tilts it **up**.
For a ramp whose top face should follow `z = s·x` (slope angle `β = atan(s)`):

```python
ang = math.atan2(z1 - z0, x1 - x0)                        # the chord's own inclination
body.SetRot(chrono.QuatFromAngleAxis(-ang, chrono.ChVector3d(0, 1, 0)))   # NOTE THE MINUS
body.SetPos(chrono.ChVector3d(cx + math.sin(ang) * T / 2, cy,             # step DOWN the surface
                              cz - math.cos(ang) * T / 2))                # normal (-sin, 0, cos)
```

The two lines use **opposite** signs of `ang` and that is correct — the rotation is negated,
the offset is not.

This fails silently and looks like a physics bug, not a geometry one. A flow released on a
sign-flipped flank creeps *backwards* off the top of the ramp: the front never leaves the source
while the trailing edge marches uphill. A beach built the same way slopes away from the sea, so
the wave runs off the end instead of up a shore. Sanity-check by printing the top-face height at
both ends before running anything: `flank_z(x0)` should equal the box centre `+ cos(ang)·T/2` at
that end.

### Small bodies: the collision envelope, and when the global setter does not help

Chrono's default collision envelope is **0.03 m**, sized for a scene a few metres across.
Any body whose smallest feature is comparable to that — grains, pellets, flakes, debris,
fasteners — is silently given a collision shape far larger than its geometry.

Measured, PyChrono 10.0, a 7 mm × 2.1 mm `ChBodyEasyCylinder`:

| Setting                                                      | `GetCollisionModel().GetEnvelope()` | Body AABB (m)              |
|--------------------------------------------------------------|-------------------------------------|----------------------------|
| default                                                      | 0.03                                | 0.127 × 0.1225 × 0.1225    |
| after `ChCollisionModel.SetDefaultSuggestedEnvelope(0.0004)` set before `ChSystemNSC()` or after the body was built | **still 0.03** | **still 0.127** |
| after `body.GetCollisionModel().SetEnvelope(0.0003)`         | 0.0003                              | 0.0086 × 0.0037 × 0.0037   |

**`SetDefaultSuggestedEnvelope`/`Margin` reach only collision models built after the call, and
`ChSystemNSC()` resets both** (contact `geometry.md`, "But AFTER `ChSystemNSC()`"). Set them
after the system and before the first body, or per model after build:

```python
ENVELOPE, MARGIN = 0.0003, 0.0002                 # a fraction of the SMALLEST feature
b = chrono.ChBodyEasyCylinder(chrono.ChAxis_X, 0.00105, 0.007, 1450, True, True, mat)
b.GetCollisionModel().SetEnvelope(ENVELOPE)       # per model: works regardless of construction order
b.GetCollisionModel().SetSafeMargin(MARGIN)
```

Do it for the **floor too**, or small bodies "land" an envelope's height above it.

The failure this causes does not look like a contact bug. With 380 grains in a 90 mm clump,
every pair was inside the inflated envelope (64610 contacts of a possible 72010), and NSC
resolved the mutual overlap by throwing them apart: bodies left at 200 m/s, every position
went NaN within 0.08 s, and a quadratic fitted to the "trajectories" returned a gravity of
−140 m/s². Check `body.GetTotalAABB().Size()` against the body's real dimensions before
blaming the solver, the time step, or the initial conditions.

Related, same scale: a body 2 mm across moving at 3 m/s travels twice its own length in a
1.5 ms step and Bullet's discrete narrow phase tunnels. Size the step so per-step travel is
a fraction of the smallest body.

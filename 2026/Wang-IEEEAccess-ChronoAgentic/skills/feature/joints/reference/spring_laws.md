# Custom spring laws and mirrored rest angles

Read for nonlinear RSDA/TSDA functors, equilibrium offsets or mirrored limbs.

### Custom spring-damper laws: `ChLinkRSDA` / `ChLinkTSDA` + a director functor

For any non-linear restoring law (quadratic drag, hydrodynamic damping, a piecewise
spring) subclass the Python director base and register it — the exposed names are the
TOP-LEVEL `chrono.TorqueFunctor` (rotational, `ChLinkRSDA.RegisterTorqueFunctor`) and
`chrono.ForceFunctor` (translational, `ChLinkTSDA.RegisterForceFunctor`). There is no
nested `ChLinkRSDA.TorqueFunctor` in PyChrono 10.0 — `hasattr` on it returns False.

```python
class HydroTorque(chrono.TorqueFunctor):                  # -k*theta - Cv*w - CD*|w|*w
    def __init__(self, k, cv, cd):
        super(HydroTorque, self).__init__()               # MUST call: SWIG director setup
        self.k, self.cv, self.cd = k, cv, cd
    def evaluate(self, time, rangle, angle, vel, link):   # exact 5-arg signature
        return -self.k * (angle - rangle) - self.cv * vel - self.cd * abs(vel) * vel

hydro = HydroTorque(k, cv, cd)          # KEEP A REFERENCE — see below
rsda.RegisterTorqueFunctor(hydro)
```

Three failure modes, each of which costs a run:

- **The functor MUST be held in a live Python reference.** C++ stores only a raw
  pointer, so `rsda.RegisterTorqueFunctor(HydroTorque(k, cv, cd))` passes a temporary
  that Python garbage-collects immediately; the first `DoStepDynamics` then dies with
  `RuntimeError: SWIG director method error. Error detected when calling
  'TorqueFunctor.evaluate'`. Bind it to a module-level name or an attribute of an object
  that outlives the stepping loop; a builder-function local is collected when the builder
  returns.
- **Initialize the link at the EQUILIBRIUM pose, then displace.** `ChLinkRSDA`/
  `ChLinkTSDA` capture their reference frames at `Initialize(...)`, so building the body
  already rotated/translated to a release offset bakes that offset in as the zero: the
  spring reads `GetAngle() == 0` at t=0 and the model rings about the wrong equilibrium.
  Build at rest → `Initialize` → `SetRestAngle`/`SetRestLength` → only then apply the
  offset (rotate exactly about the joint point so the joint constraint stays satisfied).
- **Sign convention:** `ChLinkRSDA.GetAngle()` is measured body-2-relative-to-body-1, so
  `Initialize(moving_body, ground, frame)` reports the NEGATIVE of the moving body's
  rotation. Negate when logging, or swap the body order. The dynamics are unaffected
  (the restoring law is symmetric) — only the recorded channel flips.

## Mirrored `ChLinkRSDA` limbs need OPPOSITE rest angles

`ChLinkRSDA::CalcAngle` returns `-beta` measured from body1's x-axis to body2's
(`src/chrono/physics/ChLinkRSDA.cpp:123`), so `GetAngle()` is a signed quantity
that depends on how each body was BUILT. Two mirrored limbs of one symmetric
mechanism therefore have opposite `d(GetAngle)/d(theta)`:

```
upper limb (phi = -theta)     th=0.30 -> GetAngle=-0.0500   th=0.40 -> +0.0500
lower limb (phi = theta - pi) th=0.30 -> GetAngle=+0.0500   th=0.40 -> -0.0500
```

Give both the same `SetRestAngle` and one limb is driven the wrong way. In an archery example
a shared `-0.05` pushed the lower limb further back while the upper relaxed: the
bow went limp before the draw even started (string tension 22 N -> 5.9 N inside
100 ms), the asymmetric pull levered the nocking point off the arrow, and the shot
never happened. The tell is a limb angle that SETTLES AT ITS REST VALUE while its
mirror image moves.

**Derive the sign from the built pose, never hard-code it** (e.g. from the sign of
the construction quaternion's `e2`), so a later mirror change cannot silently
reintroduce it. Not mechanically greppable: nothing in the call text is wrong —
both `SetRestAngle` calls are well-formed and the defect lives in the relationship
between two quaternions built elsewhere.

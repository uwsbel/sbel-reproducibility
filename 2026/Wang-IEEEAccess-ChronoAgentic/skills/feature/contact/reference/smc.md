# Contact: smc

Read when: Every SMC scene: coefficients, effective masses, explicit stability, contact manifolds and terrain/FEA pairs.

These detailed cases retain the original measured recipes. Their numeric examples
are not permission to change user-owned plan values. Relative `reference/` paths
refer to `skills/feature/contact/`. Current repo and entrypoint hard rules take
precedence over historical examples.

### Momentum-transfer chains (Hertzian SMC)

For Newton's cradle / ball-line demos where an impulse must travel through a
chain of touching bodies:

```python
sys = chrono.ChSystemSMC()
sys.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
# Enum is the NESTED chrono.ChSystemSMC.Hertz — NOT chrono.ContactForceModel_Hertz
sys.SetContactForceModel(chrono.ChSystemSMC.Hertz)

mat = chrono.ChContactMaterialSMC()
mat.SetYoungModulus(2.0e9)  # NOT real steel 2e11 — see note below
mat.SetPoissonRatio(0.3)
mat.SetRestitution(0.99)
```

- **Timestep: dt = 1e-4.** Stiffness sets the timestep: real steel E = 2e11
  would need dt ~ 1e-6 (millions of steps — too slow). E = 2e9 is steel-like
  but tractable (~3–4 mm Hertzian squish) — a deliberate solvability trade-off.
- **`SetRestitution` semantics differ in SMC**: it tunes the contact *damping*
  toward the target coefficient of restitution (a continuous force term), not a
  rigid-impulse velocity ratio as in NSC.
- The SMC system still needs `SetCollisionSystemType(BULLET)`; the default SMC
  solver handles bilateral joints (e.g. pendulum hinges) fine — no PSOR needed.

### Extreme mass ratios in SMC — two traps that each cost a full iteration

Both were measured in a reduced-order contact test with a 35 kg sole pressing six
2.17 g rings. They bite whenever one SMC contact pair spans several orders of
magnitude in mass, which is common: a foot on a can, a hammer on a nail, a
vehicle on debris.

**1. A FIXED body still reports its own mass to the contact pair.** Chrono sizes
both SMC coefficients from the pair's *reduced* mass
`m_eff = m1*m2/(m1+m2)`, read via `GetContactableMass()` (`ChContactSMC.cpp:23`),
and there is **no special case for `SetFixed(True)`**. A fixed 2400 kg/m³ post of
d 0.060 x h 0.0285 m returns `GetContactableMass() = 0.1934 kg`, so a 35 kg body
landing on it is damped as if it weighed 0.19 kg: the delivered restitution came
out ~0.85 against a material `SetRestitution(0.05)`, and the "floor" behaved as
an almost-elastic spring that stored 14.3 J at a 20 kN peak and gave it back.
**Fix: give every fixed body that receives a heavy impact an inert large mass**
(`post.SetMass(1.0e4)`, and the same for the floor). It never enters the
dynamics — the body is fixed — but it makes `m_eff` the *moving* body's mass,
which is the physically right reduced mass for an impact against ground.
Verify by predicting the rebound: `zeta = gn / (2*sqrt(kn*m_moving))`.

**3. A MULTI-POINT manifold multiplies the damping by sqrt(N).** Same
`ChContactSMC.cpp` mapping, a different way in: with `Hertz` + material
properties Chrono sizes **both** `kn` and `gn` *per contact point*, each from the
pair's **full** reduced mass. A body whose collision model is a ring/array of N
shapes closes N points at once, so it sees `N*kn` and `N*gn` and its damping
ratio is **sqrt(N) times** the single-point value the `SetRestitution` mapping is
designed to deliver. `Sn`, `eff_radius` and `delta` all cancel in that ratio, so
**zeta depends only on `cr` and N** — which is exactly why the collapse is
invisible to every stiffness, penetration and squish number you would normally
check. In a tire contact example a 9 kg tire built as a 24-sphere torus ring, material
`SetRestitution(0.50)`, delivered a rebound ratio of **0.0799**: it landed with a
single small hop and stopped dead. It cost a full record iteration.

**Fix: invert the mapping and feed Chrono the input, not the target.** Keep the
scored rebound ratio and the material field as two separately named quantities —
they are not the same number — and derive the input from the manifold the body
actually closes:

```python
# zeta(e) = -ln(e)/sqrt(pi**2 + ln(e)**2);  e_of(z) = exp(-z*pi/sqrt(1-z*z))
cr_input = e_of(zeta(rebound_target) / math.sqrt(n_shapes))
mat.SetRestitution(cr_input)          # NOT rebound_target
```

Then **measure N and calibrate** — do not trust the closed form. In a tire contact example the
same law was wrong in both directions: ~2x under at N=5-9 and ~30% over at N=24.
Log the realized first-contact point count next to the delivered ratio, and pin
the input from two measured `(cr_input, ratio)` points rather than re-solving.
A flat, symmetric release closes the full ring (N=24 measured median = max) and
is reproducible; a tilted one closes a 5-to-9 point edge and is not — the same
run's 6 deg release tilt made the manifold, and therefore the delivered
restitution, an accident of attitude.

**2. Hertz stiffness is penetration-dependent, so deep overlap is a runaway.**
`kn = (4/3)*E_eff*sqrt(R_eff*delta)` (`ChContactSMC.cpp:75`), and `R_eff` falls
back to the `ChCollisionInfo` default 0.1 m whenever Bullet cannot evaluate
curvature (box-vs-cylinder-cap, for one). The explicit damping bound
`dt < 2*m_eff/gn` therefore *tightens as penetration grows*: in a shoe contact example it was
2.80e-5 s at the 0.082 mm equilibrium penetration (1.4x the chosen dt) but
1.58e-5 s at 1 mm of overshoot — below dt. The overlap grew 0.5 -> 2 mm over
66 ms and the run then diverged to -19 km.
**Fix: `sys.SetContactForceModel(chrono.ChSystemSMC.Hooke)` plus
`sys.SetCharacteristicImpactVelocity(v)`.** Hooke's `kn` is constant in
penetration, so the stability margin cannot be eroded by a transient. Prefer
Hooke over Hertz for any impact-driven scene with a large mass ratio; keep Hertz
for the momentum-transfer chains above, where equal masses keep `m_eff` sane.

Worked example: `history/newton_cradle/iteration_003` (~96% transfer, slow
symmetric decay).

### SMC contact is EXPLICIT even under an implicit stepper — and HHT crashes on it

`ChContactSMC::ContKRMmatricesLoad` has its **body commented out** in this Chrono build
(`src/chrono/physics/ChContactSMC.cpp:421`), so the contact Jacobian is never assembled.
The penalty force is therefore an **explicit** term inside whatever stepper you chose:
HHT integrates a stiff spring it cannot see in K/R, and the implicit stepper buys the
contact exactly nothing. In a loaded arch example (plates stacked on an FEA arch, `dt = 5e-4`) it
diverged into a hard **native crash — SIGBUS in `libChrono_core.so`**, no Python
traceback and no NaN in the CSV to diagnose from. One iteration.

**Fix that worked:** Hooke force model with material properties OFF and explicit
coefficients, plus the linearized implicit stepper:

```python
sys.SetContactForceModel(chrono.ChSystemSMC.Hooke)
sys.UseMaterialProperties(False)      # SYSTEM method on 10.0 — see the trap below
mat.SetKn(kn); mat.SetGn(gn)
sys.SetTimestepper(chrono.ChTimestepperEulerImplicitLinearized(sys))
```

**`UseMaterialProperties` is a `ChSystemSMC` method, NOT a material method.** Introspection on
`pychrono10` found no `SetUseMaterialProperties` attribute on `ChContactMaterialSMC`;
the switch lives on
the system. Written the old way it raises `AttributeError` at build time, or — worse, if
you wrap it in a `try` — silently leaves material-property derivation ON, so the `kn`/`gn`
you set are ignored and the contact runs on values derived from `E`/`nu` that appear
nowhere in your plan.

### `SetGn` is a COEFFICIENT, not the realized damping — Chrono multiplies it by the effective mass

In the non-material-properties Hooke branch (`ChContactSMC.cpp:85-90`) Chrono computes
`gn_realized = eff_mass * mat.gn` with `eff_mass = m1*m2/(m1+m2)`, while `kn` passes
straight through. So `SetGn(x)` does **not** give you `x` N.s/m, and any damping-ratio
or explicit-stability arithmetic done on the input value is arithmetic on a number the
solver never applies. In a plastic deformation example a plan pinned "gn 54 N.s/m per contact point"; the
realized value was **4.0 N.s/m** — zeta 0.037 against a designed 0.50, a 13.5x shortfall
— and the plan's `explicit_damping_margin` row was computed on the phantom. The fix is
to solve for the input: `SetGn(gn_target / eff_mass)`.

Two traps in computing that `eff_mass`:
- **An FEA contact surface reports a 1.0 kg stub.** `ChContactSurfaceMesh`'s
  `GetContactableMass()` returns a hardcoded `1.0` (`ChContactSurfaceMesh.h:148-151`),
  so the `eff_mass` Chrono actually multiplies by is `m_rigid * 1.0 / (m_rigid + 1.0)`,
  not anything physical.
- **That stub mass is the wrong one for STABILITY.** The oscillator that has to stay
  stable is the rigid body against the boundary *triangle* it touches, whose real mass is
  a small fraction of the mesh. These are two different numbers and a plan that merges
  them under one name will silently size its margins on whichever it happened to write
  down. Pin both, name them separately (`m_eff_chrono` for the `gn` conversion,
  `m_eff_contact` for the stability rows), keep the smaller one for the margins, and
  **print both realized values from the run** so the log and the plan cannot disagree.

**Also pin `kt`/`gt`.** They default to `2e5`/`20` (`ChContactMaterialSMC.cpp:28-38`) and
the Hooke branch passes `kt` through untouched, so a plan that pins only `kn` can find the
*tangential* mode is the binding explicit one — in the plastic deformation example, 38.2 steps/cycle against the
85.5 the contract claimed from `kn` alone. Setting `kt = kn` makes the reported
steps/cycle binding in both directions.

### A zero contact envelope makes every new contact point born already penetrating

The `ChSystemSMC` default envelope is `0`. With a deformable body sliding new triangles
into contact, each new point is created at finite penetration and delivers a step-sized
force impulse that no damping margin can absorb — those margins govern an
*already-established* spring. A plastic deformation example measured the result on an FEA figure pressed by a
plate: the contact set changed ~**3190 times per second** at `dt 1e-4`, `f_contact` spiked
to 258.8 N against a 40 N command (median 31.9 N), node speeds reached 2.96 m/s against a
0.12 m/s plateau, and `vm_max` hit 530x the material's yield stress. Pinning
`SetDefaultSuggestedEnvelope(5e-4)` (with a matching margin) dropped it to 372 changes/s
with `f_contact` max 52.2 N, tracking the command — a 200x reduction in the stress spike,
for a 0.5 mm flattening of the contact patch. Pin the envelope explicitly and account for
it in your standoff arithmetic (contact opens at `sweep + envelope`), rather than spending
a `dt` halving on chatter an envelope removes outright.

Size `kn`/`gn` against the **explicit** stability limit below, never against an implicit
one.

### A flat box-on-box contact is a MULTI-POINT manifold — divide your stability arithmetic by the point count

Chrono generates one contact point **per corner** of a coincident square face: four
points, each carrying the FULL `kn` and the FULL `gn` you set. A loaded arch example measured it
directly — settled sink under one 1.61 kg plate was 49.4 um against the 197.4 um that
`mg/kn` predicts, i.e. `k_eff = 3.20e5 = 4.00 * kn` — and every single-point calculation
in the contract was wrong by that factor of 4. Consequences, all of them real:

- a `gn` sized per-point sat **2.5x past** the explicit stability limit of the pad's
  *rocking* mode and pumped energy in: delivered restitution **1.95**, energy creation.
- the derived contact sink was 4x too large, so subtracting it turned a genuine 152 um
  separation into an inferred 4.3 um and sent one repair at nothing.

So: **print the actual contact-point count and the total normal force, and derive
`k_eff = F_total / sink` from the settled state** rather than from `kn`. Then every
stability number uses `N*kn` and `N*gn`. A census whose count is not what you assumed
should fail at BUILD, not six seconds into a render.

For an explicit spring-dashpot the per-step amplification matrix is

```
A = [[1 - a, dt*(1 - b)],
     [-a/dt,     1 - b ]]        a = kn*dt^2/m_eff,  b = gn*dt/m_eff
```

whose determinant is exactly `1 - b`. Two consequences worth stating plainly:

- **`b <= 2` is a hard limit INDEPENDENT of `kn`.** A stiffness sweep cannot move a
  damping-driven instability — the loaded arch example burned a sweep discovering this
  (rho stayed 3.19-3.42 across the whole range).
- **`gn` has a WINDOW, not a ceiling.** For an overdamped pair the spectral radius
  RISES back toward 1 as damping increases, so "more damping" is not monotonically
  safer. Keep `b <= 1.7` and `rho <= 0.90` with at least 10 steps per contact cycle,
  and check EVERY mode — the binding one is often not the translational pair but a
  ROCKING mode at `m_eff = I/r^2`, several times lighter.

Per-step amplification is **amplitude-independent**, so an energy-injecting contact
shows up as a delivered restitution that is *not* monotone in impact speed — if your
worst offender is your slowest impact, suspect the instrument or the manifold, not the
physics.

### An open-container proxy multiplies GROUND manifolds — give it exactly ONE floor-touching shape

The multi-point rule above counts points inside one manifold. A **compound** proxy
multiplies the manifolds themselves, and the count is set by how many of its shapes
reach the body's foot.

`naturalists_cabin_specimens` built crates, baskets and a hamper as an open box: a floor
slab plus four upstands, every one of them extending down to the body foot. Each upstand
therefore formed its OWN box-vs-slab manifold against the ground — up to 20 contact
points where the intent was 4 — and Chrono charges every point the full `kn`/`gn`. With
`N*gn*dt/m_eff <= 2` binding per mode, an EMPTY crate has the smallest rocking modal
mass in the scene (`I/r^2` = 0.846 kg), which scored **3.328**: energy injection. It
rolled a 2.0 kg crate **168.15 deg** and 0.25 m during a hold window in which nothing
touched it, while the same proxy family loaded with props (higher modal mass) sat still
and hid the cause. The two crates were the only bodies with residual settle motion —
1.62 deg and 1.21 deg against <=0.01 deg for all 30 other floor bodies, including a 55 kg
bed — which is the signature to look for.

The fix is geometric, not numerical: **raise every upstand above the floor slab so an
open container touches the ground with exactly one shape.** Footprint, interior plane
and declared inertia are unchanged; the crates went 3.328 -> 0.666, floor baskets
2.316 -> 0.463, the hamper 1.189 -> 0.238.

- Count ground-touching shapes per compound body at BUILD and assert on the damping
  ratio of the WORST one, empty.
- Do not size stability against the loaded case. Load raises `m_eff` and masks the
  instability until an unloaded instance of the same family appears.

## SMC on PyChrono 10: the contact Jacobian is COMPILED OUT

`ChContactSMC::CreateJacobians()` (`src/chrono/physics/ChContactSMC.cpp:313`) and
`CalculateJacobians()` (`:331`) have their **entire bodies commented out** on this build.
`Reset()` still calls them under `if (IsContactStiff())` (`:239-242`), but `m_Jac` stays
`nullptr` and `InjectKRMMatrices` inserts nothing (`:417`).

Consequences, all verified by measurement:
- **`ChSystemSMC::SetContactStiff(True)` buys nothing.** An A/B across both arms produced
  bit-identical trajectories (same guard-trip time, same z to 4 decimals). Do not spend a run
  on that experiment, and do not let a plan justify a time step by appealing to implicit
  contact.
- **Every SMC contact force is explicit, so two bounds are HARD**: `omega*dt < 2` on the
  stiffness term and `gn*dt/m < 2` on the damping term. Print them at build time at several
  penetration depths rather than at one — they grow with depth (`omega*dt ∝ delta^(1/4)`), so
  a margin computed at rest says nothing about the crush.
- Because `omega*dt ∝ delta^(1/4)`, **halving dt buys 16x in penetration margin, not 2x.**
  Measured: `omega*dt` 2.061 at a 6.088 mm peak (blow-up one sample later) → 1.030 at half the
  step, moving the destabilising depth from 6.1 mm to 86 mm.
- **Softening the contact modulus is a trap.** With the load fixed, `delta ∝ (F/E)^(2/3)` and
  `omega ∝ E^(1/3)`, so 8x softer buys only 2x in `omega*dt` while growing penetration 4x —
  and the composite is capped by the *other* material anyway (`E_eff` series), so 8x on one
  side was only 5.46x on the pair. It ends with contact compliance dominating the very
  deformation you are measuring.
- `SetRollingFriction` composes but does nothing:
  `ChDefaultContactForceTorqueSMC::CalculateForceTorque` ends `return {force, VNULL}`, and the
  custom force model has no SWIG director. There is no rolling resistance available in SMC.

## A FIXED collidable still reports its own mass — and library helpers leave it at 1.0 kg

Chrono sizes `kn`/`gn` from the reduced mass `m1*m2/(m1+m2)` via `GetContactableMass()`
(`ChContactSMC.cpp:23`) with **no fixed-body special case**. `RigidTerrain::AddPatch` never
calls `SetMass` (`RigidTerrain.cpp:156`), so every patch body — road slabs included — arrives
at ChBody's default **1.0 kg** and mis-damps everything that lands on it. Give fixed
collidables an inert large mass (`SetMass(1.0e4)`); it never enters the dynamics because the
body is fixed.

**But check WHICH side is wrong before "fixing" it.** Raising the ground's mass alone made a
lightweight FEA ball WORSE (reduced mass 0.5 → 1.0 kg, `gn` x1.41). Where the *other* side is
an FEA contact surface, its `GetContactableMass()` is itself a stub returning 1.0 kg (see
`feature/fea`), and the real repair is a per-pair `AddContactCallback`. Fix the pair you have
measured, not the one the lint rule happened to name.


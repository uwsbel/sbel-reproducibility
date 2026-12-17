# Constraint initialization, load paths and stability

Read for release offsets, added inertia, unilateral travel stops, heavy/light constrained chains or multi-support structures. A reduced chain is not a substitute for a required continuum deformation model.

### Setting an initial offset: displace the WHOLE constrained assembly, not one body

A link captures the relative pose of its two bodies at `Initialize(...)`. So when a scene is
built at equilibrium and then displaced to a release/start position, moving only the "main"
body leaves every link to its welded or jointed neighbours violated at t = 0, and the solver
closes that gap in the first step with an impulsive kick — unphysical startup energy, and
bodies that visibly lag or snap in the first frames. (Caught at the first-frame gate in
`foswec_free_decay_sandia`: the platform was pitched 8.4° for a decay test while both welded
flaps stayed bolt upright in the first frame.) Apply the release offset as one rigid-body
transform over every body the constraints tie together:

```python
def displace_assembly(bodies, pivot, q, shift):     # q about pivot, then translate by shift
    for b in bodies:
        b.SetPos(pivot + q.Rotate(b.GetPos() - pivot) + shift)
        b.SetRot(q * b.GetRot())

displace_assembly([platform, flap1, flap2], pivot, chrono.QuatFromAngleY(theta0), chrono.VNULL)
```

A single body rotating about its own joint is the one safe exception — rotate it exactly
about the joint point and the constraint stays satisfied by construction. The first-frame stills are
what catch this: a constrained neighbour sitting in its undisplaced pose in frame 0 is the
signature. It is easy to miss numerically, because after the snap the dynamics are governed
by the correct inertia and a period check still passes.

### Added mass: fold it into the body, don't reach for `ChLoadBodyInertia`

`chrono.ChLoadBodyInertia(body, offset, m, IXX, IXY)` does add an added-mass/inertia
term, but it contributes KRM (stiffness/damping) matrices, so the default NSC solver
refuses the system: `ChSolverPSOR: Can NOT use PSOR solver if the system includes
stiffness or damping matrices`. It then needs a direct solver (`ChSolverSparseQR`), and
HHT on top of that can stall at the minimum step size. When each test releases exactly
ONE degree of freedom, folding the added mass straight into the body's `SetMass` /
`SetInertiaXX` is exact, keeps the default solver, and is far more robust. Reach for
`ChLoadBodyInertia` only when several DOFs are live at once and the anisotropy matters.

### Travel limits are unilateral VI constraints, not springs

`ChLinkLock`'s `LimitZ()` / `LimitX()` etc. are **pure unilateral constraints**:
`ChLinkLimit()` sets both `constr_upper` and `constr_lower` to
`ChConstraint::Mode::UNILATERAL` (`ChLinkLimit.cpp:19`), `SetMin`/`SetMax` activate
them (`:61,:72`), and `ChLinkLock::InjectConstraints` re-injects every active limit
each step (`ChLinkLock.cpp:1301`). They carry **no stiffness and no damping** unless
you set a cushion: `GetForceTorque` (`ChLinkLimit.cpp:158`) only produces a force
inside `m_min < x < m_min + m_minCushion`, and `m_minCushion` defaults to **0** — an
empty interval, so `m_Kmin`/`m_Rmin` are unreachable.

The consequence is a solver-conditioning problem, not a stiffness one. In a shoe contact example,
a 35 kg load ran through five travel stops in series with 2.17 g bodies between them.
That Delassus operator is conditioned like the mass ratio (`kappa ~ 1.6e4`); PSOR
converges like `1 - 1/kappa` and gets its default 50 sweeps, so the stops **leaked**
0.77 mm past the limit — and `IntLoadConstraint_C` then loaded
`max(c*violation, -recovery_clamp)`, pushing each joint apart at up to the 0.6 m/s
default and blowing the mechanism apart at ~3 m/s.

- **Diagnose it by measuring the violation, two-sided.** A one-sided check reads
  `0.000000` while a joint has opened 14 cm. Report `max(compression, extension)`.
- **Mitigate with the solver**, not with a penalty stop: `Type_BARZILAIBORWEIN`
  converges like `sqrt(kappa)`, and cap `SetMaxPenetrationRecoverySpeed` (0.02 is
  ample; bilateral drift is ~1e-9 m/step). A penalty stop stiff enough to hold the
  load usually needs `2/omega` at or below your dt.
- **The real fix is to remove the load path.** No solver setting rescues a chain of
  unilateral stops separated by gram-scale bodies. Carry the load through *geometry
  against ground* — a fixed collision body the heavy part lands on — so the effective
  mass at the contact is the heavy body against ground rather than a light link.

#### Corollary — a lumped reduced-order CRUSH COLUMN is this pathology by construction

Modelling a crushable object as N light rings on a chain of prismatic joints with
unilateral `LimitZ` stops, struck by a heavy body, IS the configuration above — the
mass ratio does the damage, not the crush law. A crush column example (hammer on an empty 355 mL
can) ran four iterations, each of which removed a *genuine, separately confirmed*
defect, and the ejection reappeared one layer down every time:

1. `LimitZ` sign inverted — the column could not compress at all, only telescope open.
2. The crush force functor was a **rectifier at zero load**: a bare `-c*vel` damper on
   an open interface resisted closing and did nothing on opening, injecting
   2352 m/s^2 into 2.17 g rings *before the striker ever arrived*. Guard both ends:
   `x <= 0 -> 0.0` AND `f <= 0 -> 0.0`.
3. The unload branch then left a **force-free dead zone** up to 19 mm wide below
   `x_peak - delta_u`; rings traversed it ballistically and every re-entry was a
   high-speed impact that saturated the force cap.
4. Closing that zone with a permanent-set backstop that rides up with the fold moved
   the load onto the *stop* instead: at the end state every joint sat frozen to the
   micron on its own rigid backstop with the crush element reading **exactly 0 N**,
   so a 3.93 kg striker (1813:1 against a 2.17 g ring) was carried entirely by a
   chain of unilateral constraints. Two single-step samples at the travel stop put
   1400 N on a 2.17 g ring — 6.5e5 m/s^2, i.e. dv = 5.2 m/s in one 8 us step — and the
   column launched; the terminal blow-up created 631.6 kg*m/s against a 0.013 kg can
   with zero contacts and no logged force.

The lesson is the ratio, not the parameters: **before committing a lumped crush
column, check the striker-to-segment mass ratio.** At ~1800:1 no crush-law shape,
force cap, `dt`, or contact stiffness rescues it — every fix relocates the load to
the next rigid element in the chain. Either the load path terminates in a
grounded body (per the rule above) or the deformable part needs real continuum
elements, not a lumped chain.

**Instrument the whole load path or you cannot attribute the failure.** The crush column example's
contact census counted only ring-ring and hammer-ring pairs, so three consecutive
reviews read `n_hammer_ring = 0` during the ejection as "no contacts" when it only
ever meant "not logged" — the support contact (ring-on-bench) had no channel at all,
and neither did the `LimitZ` constraint reactions that were actually carrying the
load while the logged crush force read zero. A census must cover every pair in the
load path INCLUDING the ground/support contact, and a force channel that omits
constraint reactions must say so in its own label.

### Two ball joints are a MECHANISM, not a structure — count the FREE rotations, not the locked translations

`SetConstrainedCoords(True, True, True, False, False, False)` — three translations locked,
three rotations free — **is a ball joint**. Put one at each springing of an arch (or each
end of any span) and the two of them define an **axis**: everything between them rotates
freely about it with identically zero strain energy. It is an inverted pendulum with the
structure's mass above the axis, and no section property can stiffen it — a loaded arch example
measured out-of-plane strain energy of **1.1e-7 J/rad²** and confirmed that widening the
member would have cost 17-33% of the intended sag and still failed.

How it presents, which is why it survived two iterations and a misdiagnosis as buckling:

- a **bit-exact zero** in the lateral channel for as long as the loading stays symmetric —
  a mechanism has zero stiffness AND zero forcing, so the witness reads 0.0 and certifies;
- then, the instant symmetry breaks, an **exponential runaway** at the rigid-body gate rate
  `sqrt(g*Σ(m·h) / Σ(m·h²))` — amplitude-independent, undiminished after the disturbance
  settles. Measured 6.20/6.22/6.10 /s against a predicted 6.49. That looks exactly like
  lateral-torsional buckling and is not.

**Fix: a CYLINDRICAL hinge, free about the bending axis only.** With identity link frames
the flag axes ARE world axes, so this is the whole change:

```python
sup = chrono.ChLinkMateGeneric()
sup.Initialize(end_node, pier, chrono.ChFramed(pos))          # identity rot -> world axes
sup.SetConstrainedCoords(True, True, True, True, False, True) # free about +Y only
```

It costs the in-plane response **nothing** — in-plane bending uses exactly that rotation,
and the loaded arch example's sags reproduced to four significant figures across all four load steps
after the change. Note the symmetric arch was never "safe, just untriggered": with ball
joints its out-of-plane critical load ratio is **0** on every span, whatever the section.

### A constraint to ground is NOT a free stabiliser (FAILED FIX)

The mirror image of the same trap, and it is tempting because it looks harmless:
adding a `ChLinkLockPrismatic` between a heavy body and the floor to stop it tipping
is *not* an actuation violation (no motor, no prescribed motion, gravity-only fall),
but it puts 5 bilateral constraints between that heavy body and ground while contact
still couples it to gram-scale bodies. In a shoe contact example this reintroduced exactly the
ill-conditioning above on the far side of the contact: the worst VI residual went
8.674e-13 -> 1.976e-01, the travel stops leaked 0.076 m on the extension side, and
the mechanism flew apart (an independent video review saw it break into scattered
segments). **The ruling is about the conditioning of the load path, not about
actuation**, so it binds any link tying the heavy body to ground, whatever solver
settings accompany it.

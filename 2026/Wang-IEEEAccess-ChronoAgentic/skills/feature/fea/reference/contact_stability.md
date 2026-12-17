# FEA contact stability and surface construction

Read whenever an FEA mesh participates in rigid-body contact; both the loaded face inertia and the swept collision surface matter.

### An explicit SMC contact bounds `dt` by the smallest LOADED FACE, not by the membrane

A drumhead example lost one full iteration to a drumhead that went numerically unstable under the
stick: mesh KE 1.148 J against a 0.1599 J stroke (energy creation), one node holding 96.8%
of it, and 294 m/s from a 4.6 m/s tip — while the OTHER head, same stroke and same contact
material, stayed bounded. Refining the mesh and raising the tension had cut the binding
inertia without touching `time_step`.

SMC contact is EXPLICIT under `EULER_IMPLICIT_LINEARIZED` (the shell forces are implicit;
the contact pair is not), so the step is bounded by the contact pair against the smallest
inertia it can load:

```
omega_face = sqrt(kn_peak / m_face_min)          # m_face_min = sigma * A of the smallest
                                                 # loaded face, measured ON THE BUILT MESH
omega_face * dt <= 1.0                           # hard limit 2.0
kn_peak = r_eff * sqrt(delta_peak) * Kn          # Hertz, no-material-properties branch
```

Measured across three runs of the same rig: **1.09 stable, 2.06 unstable, 0.79 committed
and stable** — it separates them cleanly, which is what makes it a budget rather than a
guess. Assert it at BUILD from the constructed mesh, so a bad combination fails in seconds
instead of at the physics barrier 35 minutes later.

**Do not add a second gate on nodal mass.** The drumhead example also asserted
`omega_node*dt <= 0.3` and it aborted a launch the face criterion allowed. On a polar
mesh the minimum-mass node touches exactly six minimum-area faces, so
`m_node_min = 2*m_face_min` IDENTICALLY and `omega_node*dt = omega_face*dt/sqrt(2)` — a
fixed multiple of the gate, carrying no independent information and only re-expressing the
first at a different threshold. Print it as a diagnostic if you like; gate on one.

## FEA contact surfaces: three traps that each cost a full iteration

A closed thin-shell body (`ChElementShellBST` icosphere + `ChContactSurfaceMesh` +
per-element `ChLoaderPressure`) run over by a vehicle. Each of these destroyed a run and
each is invisible in the exit code.

- **Self-contact is objective-dependent.** The exclusion below applies only when
  nonadjacent surface self-contact is not needed. Crushing/folding shells require
  contact between folds: do not globally disable it to avoid adjacent-face overlap.
  Verify suitable adjacency filtering in the installed implementation; if unavailable,
  block the required folding solve rather than letting folds pass through each other.
- **`ChContactSurface` SELF-COLLIDES BY DEFAULT.** `ChContactSurface::ChContactSurface(...)
  : m_self_collide(true)` (`src/chrono/fea/ChContactSurface.cpp:18`). Every pair of
  sphere-swept faces that SHARES AN EDGE overlaps by up to `2*sweep` **by construction**, so a
  320-triangle shell pushes itself apart at ~480 edges with no external agent — the ball's
  `zmin` went 0.0022 m → 1192 m in 42 steps with the tire still 1.8 m away. Call
  `DisableSelfCollisions(family)` **BEFORE** `AddFacesFromBoundary`: the header
  (`ChContactSurface.h:34`) says the family is stamped onto each face as it is added, so the
  ordering is load-bearing. Chrono's own pressurised FEA tires route the same surface through
  a collision family for exactly this reason (`ChTire::SetContactSurfaceType(type, dim,
  collision_family)`). Then assert the ball's family differs from every partner's — a shared
  family switches the scored contact OFF silently.

- **Clearance is measured from the SWEPT COLLISION BOUNDARY, not the node surface.**
  `ChContactSurfaceMesh` is sphere-swept, so the collision boundary sits `sweep` OUTSIDE the
  nodes. A plan seating the ball with "0.5 mm clearance" measured to the nodes put the
  boundary 0.5 mm INSIDE the road; the SMC penalty ejected a 58 g ball at ~33 m/s. Write the
  seat as the relation `z = R0 + sweep + gap`, and assert `contacts == 0` at t=0 against the
  swept boundary (`min(node z) - sweep`), never against the node surface — a node-surface
  check passes while the body is already interpenetrating.

- **`GetContactableMass()` IS A STUB RETURNING 1.0 kg.**
  `ChContactSurfaceMesh.h:148` (and `:349`, and `ChContactSurfaceNodeCloud.h:130/249`) is
  `virtual double GetContactableMass() override { //// TODO \n return 1; }`. In
  `ChContactSMC.cpp:92-104` that mass enters **only** the damping term
  (`gn = -2*sqrt(5/6)*beta*sqrt(Sn*eff_mass)`; `kn = (2/3)*Sn` is mass-free), so against a
  3.58e-4 kg node `gn` ran **53x too large** — and `ChContactSMC.cpp:170`'s
  `if (forceN < 0) forceN = 0` clamp RECTIFIES the oversized damper into an energy pump
  (0.099 m/s in, 3.2 m/s out; ~1000x energy gain). It is invisible to every stability check
  because `omega*dt` is fine. Repair it in an `AddContactCallback` on the FEA family: `gn`
  depends on restitution only through `beta`, so scale `|beta|` by `sqrt(m_node/1.0)` and map
  back to an effective `cr`. Symptom to recognise: a resting deformable body that gains
  energy on contact and departs ballistically with its shape intact.

- **Rayleigh damping must be DERIVED and must TRACK the stiffness knob.** `zeta = beta*omega/2`
  with `omega = sqrt(2E/(rho*(1-nu)*R^2))`, so a coefficient picked by analogy is meaningless:
  `beta = 0.01` delivered `zeta_1 = 78.8` (79x critical) at `E = 9e7`. Freeze `zeta_target`
  and compute `beta = 2*zeta/omega` from the current `E` on every pass — a frozen `beta`
  swings `zeta` by 22x across a decade of `E`, so a stiffness sweep silently becomes a damping
  sweep. Assert the delivered `zeta` off the constructed damping object
  (`ChDampingKirchhoffRayleigh.GetBeta()`), not off the literal.

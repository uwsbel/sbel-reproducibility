# fea — per-node penalty forces and breakable joints

Part of the fea skill. Read before applying **contact, adhesion or friction as node
forces** (`ChNodeFEAxyz.SetForce`) or before building a joint you intend to **break**
mid-run. Both patterns work well and both have a failure mode whose symptom looks
nothing like its cause.

Everything here was found the hard way building brittle-fracture, stick-slip friction
and mass-spring-cloth scenes.

---

## 1. `SetForce` REPLACES — build the whole force in one place

`ChNodeFEAxyz.SetForce()` overwrites; it does not accumulate. Two calls per step
means the first one never happened. So gravity, contact, adhesion, friction and any
applied load all have to be summed into a local `(fx, fy, fz)` and written **once**:

```python
for nd, m_nd in node_mass:
    fx = fy = 0.0
    fz = -m_nd * 9.81                       # weight
    if nd is push_node: fy += F_now         # applied load
    if nd.GetPos().z < Z_SURF: fz += ...    # contact
    nd.SetForce(chrono.ChVector3d(fx, fy, fz))
```

With `mesh.SetAutomaticGravity(False)`, so gravity is in the same sum and not applied
twice.

## 2. Size EVERY penalty from the node mass, never from a round number

An FEA node in a thin structure weighs a fraction of a gram. A cloth node at 0.02 m
spacing and 0.95 kg/m² is **0.38 g**. Habitual stiffnesses are wildly wrong for it:

| what | round number | what it means at dt = 2e-4 |
|---|---|---|
| contact `k = 4e4 N/m` | "stiff-ish" | ω = 10 260 rad/s → **3 steps per cycle** |
| Coulomb reg. `v_reg = 0.004 m/s` | "small" | damper τ = 2.8e-5 s → **0.14 steps** |

Both are explicit forces, so both go unstable immediately. In the cloth demo the sheet
left the counter at 10 m/s and reached 5 m above it. **Neither number was wrong as
physics; both were wrong as numerics, and a cloth in orbit looks nothing like the
cause.**

Choose the *frequency* first and derive the stiffness:

```python
TIME_STEP = 5.0e-5
OMEGA_C   = 2.0 * math.pi / (25.0 * TIME_STEP)   # 25 steps per contact cycle
K_CONT    = M_NODE * OMEGA_C ** 2                # k = m omega^2
C_CONT    = 1.6 * math.sqrt(K_CONT * M_NODE)     # 0.8 of critical
```

and derive the friction regularisation from its damper's time constant. Regularised
Coulomb `F = mu*N*v/max(|v|, v_reg)` is a damper of slope `mu*N/v_reg`; it needs
`m / (mu*N/v_reg) > ~5*dt`, i.e.

```python
V_REG > 5 * dt * mu * N / m_node
```

Both then rescale correctly when the grid or the step changes, which a hand-picked
number does not.

**Scale k per node, not globally**, when sections differ. A member tapering 30 mm →
9 mm has an 11× mass range between its nodes; one global stiffness gives the tip nodes
four times the root's contact frequency and they go unstable on their own while the
root looks fine.

## 3. Breaking a joint: `RemoveLink`, and RELEASE THE LOAD in the same step

To make a `ChLinkMateGeneric` fail, use `sys.RemoveLink(link)`. Under HHT + Pardiso on
FEA nodes the flag-based releases (`SetBroken`, `SetDisabled`) put the nodes at ~1e50
on the next step.

**And zero whatever was loading it.** A member carrying 450 N per half snaps; leave the
450 N on and it is now acting on a 9.5 g fragment — 47 000 m/s², 1e9 m within four
frames. It is also wrong physically: whatever applied the load can only transmit what
the fragments resist, and two 9.5 g fragments resist about 0.1 N.

```python
F_now = 0.0 if t_break is not None else ramp(t)
```

What actually throws the pieces apart is the strain energy already stored in the bent
member — `0.5*F*delta` = 0.6 J on 19 g = 8 m/s — and the FEA releases that by itself
the moment the constraint goes. You do not need to add anything.

## 4. The bending moment is the link's reaction TORQUE, and only after a step

`link.GetReaction2().torque.Length()` across a mate at the fracture plane **is** the
bending moment carried there — verified against the closed form to 0.05 % (bending case:
24.2577 vs 24.2452 N·m; axial case: 27.305 vs 27.310 N of push).

Two conditions:

- **Read it AFTER `DoStepDynamics`.** Reactions are a solver output. Read before the
  first step they come back uninitialised — as `inf`, which trips a break test on step
  zero and "snaps" everything at t = 0 under no load.
- **The force component of the same wrench is NOT the axial tension.** On a mid-member
  `ChLinkMateGeneric` it read a few newtons while 420 N was being applied. For axial
  load use `T = EA * elongation / L` instead. The torque is trustworthy; the force is
  not.

## 5. Supports land on the nearest NODE, so re-derive the span from the mesh

A support "at ±0.08 m" attaches to whichever node is nearest. With 6 elements over
0.11 m that is 0.0733, so the real span is 0.1467 m and not 0.16 m. Closed forms go as
span¹ (breaking load) and span³ (deflection), so the nominal number was 9 % low on the
load and 25 % high on the sag — enough to look like a modelling error when nothing was
wrong but the arithmetic.

```python
span_eff = sup_nodes[1].GetPos().x - sup_nodes[0].GetPos().x
F_rup    = 4.0 * M_rup / span_eff
```

Related: make one support a **roller** (x free) and the other a **pin**. Pinning both
lets the member arch and carry load in membrane tension, which stiffens it and
invalidates the simply-supported formulas you are checking against.

## 6. A mass-spring sheet is a legitimate cloth and much easier than BST

`fea.ChNodeFEAxyz` (with `SetMass`) + `fea.ChElementSpring` gives a cloth with no
neighbour-stencil bookkeeping and no shell inversion. Rest length comes from the node
positions at `SetNodes`. Six spring families over the grid:

```python
for (di, dj, k) in ((1,0,K_STRUCT), (0,1,K_STRUCT),    # weave
                    (1,1,K_SHEAR),  (1,-1,K_SHEAR),    # in-plane shear
                    (2,0,K_BEND),   (0,2,K_BEND)):     # skip-one: resists folding
```

Render it as one thin plate per grid cell, placed at the four corners' centroid and
rotated to their normal — a cloud of node markers does not read as cloth.

Prefer this to `ChElementShellBST` unless you specifically need Kirchhoff bending;
see `cloth_grasping.md` for the BST route and its negative results.


## 7. Designing a brittle break: ONE ratio sets both how little it bends and how far it flies

For "snaps cleanly with no visible bending", the deflection reached before fracture is governed
by the rupture **strain** `sigma_rupture / E` and the slenderness `L/d` — not by anything about
how the break is drawn. And the elastic energy dumped into the fragments at the instant of
release is

```
U = sigma^2 * pi * d^2 * L / (96 E)        (simply supported, centre load)
```

Both improve together as `sigma/E` falls, which is why chasing them separately wastes
iterations. This took five passes to learn on a brittle slender beam: at `sigma/E = 0.00375` it
bent 1.60 % of its span before going (visibly), and at 45 MPa it released 0.25 J into 33 g of
material, so the halves left at ~4 m/s and cleared the frame two frames after the break.
Dropping to 15 MPa gave 0.25 % bending AND 0.028 J — a clean break that stays in frame.

Two staging mistakes that cost iterations, both worth checking:

- **Release the supports too.** Left resting on their supports, the two halves merely hinge down
  and meet in a **V**, which reads on screen as the member BENDING — the exact thing a
  clean-break scene must avoid.
- **Give the fragments somewhere to land.** With the supports gone and no contact surface, the
  pieces fall straight through the floor and vanish from frame. Add a
  `ChContactSurfaceNodeCloud` (sphere radius ≥ half the node spacing) and a collidable ground.

## 8. Make the strain VISIBLE: proxy variants and fracture-face separation

Two render-side patterns for the requirement family "stretches visibly / snaps cleanly".
The FEA can be exactly right and still read as wrong on video, because the render proxies
hide what the elements are doing.

**Necking (flipped a repeated negative review to a clean pass).** The beam proxies are fixed-radius
cylinders, and the OptiX scene cannot resize a shape after build — so a rod at 18 %
strain gets longer but never thinner, and "the rod does not appear to get longer or
thinner; it simply snaps" is a fair description of a puller moving away from a
constant-diameter bar. Pre-create thinner variants of the CENTRAL elements' proxies
(0.74× and 0.52× the diameter, parked at z = −5), and have the mirror() that lays
proxies along elements pick the variant from the strain fraction:

```python
sfrac = elongation / (rupture_strain * L_rod)          # 1.0 = the rupture strain
want  = 1.0 if sfrac < 0.60 else (0.74 if sfrac < 0.85 else 0.52)
```

The waist appears where the fracture is about to happen, which is what necking IS.
Overlap the proxies ~1.55× the element length or the stretched rod renders as a
dashed line exactly when it should be visibly stretching.

**Fracture faces spring apart.** A member bent (or stretched) to rupture
carries axial strain in its fibres; when the section parts, that energy releases along
the AXIS and the two faces of a real break visibly jump apart. The FEA releases the
bending energy on its own once the mate is removed, but the axial part lived in the
removed constraint — restore it as a modest opening velocity on each half at the
`RemoveLink`:

```python
sys.RemoveLink(snap)
for h in halves:
    for nd in h["nodes"]:
        v = nd.GetPosDt()
        nd.SetPosDt(chrono.ChVector3d(v.x + h["side"] * 0.45, v.y, v.z))
```

This makes the break unmistakable in the first frame after the snap — before any
post-fracture motion (the halves folding on their supports) can be misread as
pre-fracture bending. Caveat honestly earned: on the scene it was developed for, this
improved the picture and still did not flip the review; the pattern is kept because the
gap it opens is real physics and costs nothing.

---

## 9. A released cable half WHIRLS in 3D — plan the aftermath, don't model it

Found in a rope example (thin/thick tug-of-war ropes), which burned four iterations on the
aftermath of a rope snap while every scored field had already passed. Three findings, in
the order they were learned the hard way.

**A severed half is a whirling pendulum, not a hanging one.** After `SetBroken` /
`RemoveLink` the free half rotates about its surviving anchor and *never settles*: in
the rope example the tip radius ranged 0.067–1.475 m and the final tip sat **above** its own
anchor. The reason is that `ChBeamSectionCable.SetRayleighDamping` damps **strain rate**;
rigid-body rotation of the half produces no strain, so nothing dissipates it. Do not
expect the halves to drape.

**The motion is NOT planar, even when no y-force exists anywhere.** The rope example argued —
correctly, from the force set — that its thin lane carried no out-of-plane load, so the
release "must" stay in its build plane. Measured out-of-plane excursion: **1.474 m at
`dt = 2e-4` and 1.478 m at `dt = 1e-4`** — identical at both steps, so physical, not
numerical. An ANCF cable released at high strain leaves its plane. **Never derive a
clearance from an assumed plane; derive it from the full reach SPHERE** of radius
`L_half_max` about the anchor.

**Check the sphere against EVERY body, including the one the half is anchored to.** The
same run checked its reach against the ground and against the other lane, passed both,
and then swept the free half straight through its own 0.70 × 0.60 × 2.60 m haul block —
0.25 s inside the AABB, 0.99 s beyond its far face. A pendulum anchored *on* a body
always sweeps that body: clearing it in the pull axis needs a boom longer than
`L_half_max`, clearing it vertically needs a mast that is itself inside the sphere. Only
an offset perpendicular to both is geometrically free, and it buys only that offset.

**Do not reach for contact.** The rope example tried Bullet + `ChContactSurfaceNodeCloud`
(r = 0.006, SMC `E = 2e7`, friction 0.4, restitution 0) on the rope vs the blocks only.
The pre-break physics stayed bit-identical — contact correctly never engaged before the
break — and then it diverged: node speed **58 370 m/s** (against 100 m/s without),
out-of-plane 25.3 m, and, decisively, the flailing rope reached the *other* lane's blocks
and drove that rope's strain from 0.024 to 0.088. It destroyed a scored field to fix an
unscored one. Adding a force path to control an ungoverned transient couples the
ungoverned part of the scene to the governed part — the most dangerous repair class
available here.

**The transient is chaotic, so it cannot be certified at all.** The decisive measurement:
between `dt = 2e-4` and `dt = 1e-4`, `t_break`, break strain and the thick rope's strain
agreed to **0.007 % / 0.003 % / 0.02 %**, while post-break clearances moved ~5 % and the
half-to-half distance moved **80 %** (2.858 → 1.587 m). A quantity that moves 80 % between
two validated steps is a property of one run, not of the design. Gating it certifies
nothing, and "measure it and see" can never settle it.

**So: scope the aftermath OUT at plan time.** When a scenario contains a release event
that produces free, undamped, high-energy debris, size `simulation_duration` from **the
last scored witness's own window** and end the record there. In the rope example the binding
witness was a ±0.80 s RMS pair straddling the break; the run was cut to `t_break + 0.82 s`
and every clearance became comfortable (the binding one went from −0.039 m to +0.200 m)
with no physics change at all. Had the duration been sized that way when the plan was
first written, four amendments would not exist.

**Size the safe window by ONE instrumented sweep, not by stepping.** Accumulate, in the
same per-step loop that computes the clearances, a running minimum per candidate end time,
and print a table of candidate end → per-body minimum. One run then names the largest
clean window exactly. Stepping the duration down 0.2 s at a time costs one separate
calibration solve per step and still lands on an arbitrary value. Note the safe window can be narrow — in
the rope example it was ~0.1 s wide in its binding coordinate — so re-run the sweep whenever run
length, break time or release energy changes; do not carry the old number forward.

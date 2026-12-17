# Contact: geometry

Read when: Thin or compound collision geometry, curved load paths, continuous slabs, envelope read-back and torque through flats.

These detailed cases retain the original measured recipes. Their numeric examples
are not permission to change user-owned plan values. Relative `reference/` paths
refer to `skills/feature/contact/`. Current repo and entrypoint hard rules take
precedence over historical examples.

### A collision shape thinner than the collision margin explodes

Bullet's contact margin is a fixed absolute length (~1 mm by default). A shape whose own
thickness is at or below it is permanently interpenetrating, so the solver reads a huge
penetration and fires a correction impulse: a 4 mm thick, 0.58 g body was launched to **z = 53 m**
by its own landing. Keep every collision dimension well above the margin —
thickening the *collision* box to 20 mm while leaving the *visual* thin is the standard fix,
and costs nothing physically for a body that lands flat.

### Faceted primitives inject and bleed energy on a curved contact path

Chrono's curved collision primitives are polygonal underneath, so a body rolling along the
inside of a "curved" surface is really striking a chain of flat facets. On a half-pipe this
failed four separate ways: at restitution 0 the ball bled **83%** of its release
height; at 0.55 the facet edges launched it at **35 m/s**; at a finer facet count it tunnelled
straight through; and a single concave `ChTriangleMeshConnected` still lost 52% of the height
while reporting a peak speed **12% ABOVE** the analytic value — i.e. the error is not even
one-signed, so you cannot tune it away.

**When the path is geometrically prescribed, do not model it with contact at all.** A bead on a
wire, a marble in a groove, a car on a track: use a holonomic constraint (`ChLinkLockRevolute`,
`ChLinkLockPrismatic`, `ChLinkLockPointLine`) and let energy conservation come out exact. Reserve
contact for cases where the *separation* is itself part of the answer.

**Qualification — a concave-trimesh half-pipe can work with suitable sizing.** Same shape class (a marble released high on the inner
arc of an extruded semicircular `ChTriangleMeshConnected` trough), and it accepted on
iteration_000 with 7/7 witnesses: first bottom crossing 0.2231 s at 1.0222 m/s and a peak
planar speed **4.9 % BELOW** the 1.077 m/s analytic value — the opposite sign to the 12 %
overshoot recorded above, and no facet launch at all. What differed:

| | the failing configuration | the working half-pipe configuration |
|---|---|---|
| restitution | 0 and 0.55 both tried | **0.0** |
| rolling friction | — | **0.0** (NSC rolling resistance kicks at launch) |
| facet count | "finer" (tunnelled) | 1028 tris / 516 shared vertices, closed + consistently wound |
| collision shape | — | ONE `ChCollisionShapeTriangleMesh(is_static=True, is_convex=False, 0.002)` |
| step vs marble | — | `dt` sized so peak travel/step = **2.2 % of r** |

The load-bearing differences are the last three: a single closed, consistently-wound,
shared-vertex mesh on one static non-convex shape (not a butted set — see the seam
section below), a **nonzero `sphere_swept_thickness`** so the facet chain is smoothed
rather than sampled, and a step small enough that the marble cannot cross a facet in one
step (which is what "a finer facet count tunnelled straight through" actually was — the
facets got smaller without the step following them down).

So: prefer the holonomic constraint when the path really is prescribed and you want exact
energy. But if the *contact itself* is the requested phenomenon, a concave trimesh trough
is viable — verify it with a peak-speed-vs-analytic witness, and check the sign of the
error before you trust any tuning.

### A butted row of collision bodies kicks at every seam — build ONE slab and PAINT the pattern

A tone-alternating floor, a paving ruler, a lane of panels: the alternation is what makes the
motion legible, so it is tempting to build it out of N bodies. **A tone or pattern ruler is a
VISUAL device and must never be collision geometry.** Two coplanar, zero-gap collision boxes are
still two contact partners, each carrying its own manifold, so a body crossing the join is briefly
in contact with both and the redundant manifold is resolved as a normal-direction impulse. The
join is invisible in the geometry and perfectly visible in the telemetry.

Measured on two independent runs, each of which burned an iteration on it:

| run | butted panels | after merging to one slab |
|---|---|---|
| suitcase, 13 floor panels | four-wheel spin spread 0.171 rad/s (bound 2.0e-2), friction-cone margin 0.156 (bound 0.05), 1.35e-3 m/s lost over a 3 m coast | 2.52e-3 rad/s, 2.70e-3, 2.78e-6 m/s |
| bowling lane, 10 panels | seam `v_z` kicks of 1.68e-2 and 1.15e-2 m/s (gate 1.0e-3) | 3.9e-5 and 7.3e-5 m/s |

**A body placed at exact touch ON a seam is the worst case**, and it is the one that misleads you.
The bowling ball launched at a panel join, so it straddled both panels from step 0 and resolved a
redundant double manifold — 12 contacts and 602 N against a 71.2 N static weight. That reads
exactly like a first-step NSC contact-formation transient and was diagnosed as one for a whole
iteration. Merging the lane dropped the first step from 1.8277e-2 to 3.085e-5 m/s and moved the
argmax off the launch entirely: the artifact was removed, not decomposed.

The fix costs nothing on screen. Build ONE continuous collision body spanning the whole run, and
demote the panels to `ChVisualShapeBox` at identical size, centre, coplanar top and tone — the
painted ruler stays pixel-identical (measured within 1 px of the plan's own projection) while the
N-1 internal seams cease to exist.

```python
slab = chrono.ChBody()                                       # ONE contact partner, end to end
slab.SetFixed(True)
slab.AddCollisionShape(chrono.ChCollisionShapeBox(mat, n * pitch, width, 0.20))
slab.EnableCollision(True)
sys.Add(slab)
for k in range(n):                                           # the ruler: visual shapes on that one body
    tone = light if k % 2 == 0 else dark                     # same size, same centres, tops coplanar
    panel = chrono.ChVisualShapeBox(pitch, width, 0.20)
    panel.SetColor(chrono.ChColor(*tone))
    slab.AddVisualShape(panel, chrono.ChFramed(chrono.ChVector3d(x0 + k * pitch, 0, -0.10)))
```

Markings painted on such a panel are then visual-only and must sit **proud** of the face, not sunk
into it — the [render policy and camera references](../../../baseline/render/SKILL.md).

## The envelope/margin you set back is not the double you passed

Chrono stores the collision envelope and margin as C `float`. `GetEnvelope()` on a model built
from `SetDefaultSuggestedEnvelope(0.0010)` returns **0.0010000000474974513**, and margin
`0.0005` returns **0.0005000000237487257** — the float32 images of those literals.

A transparent container example asserted the contract read-back with a `1e-12` absolute tolerance and the run died at
build time, before the first frame, on a value that was *correct*: the error is 4.7e-11, forty
times that tolerance, so the assert was unsatisfiable by construction.

Compare against the float32 image, not the double literal, and keep zero slack:

```python
import numpy as np
assert body.GetCollisionModel().GetEnvelope() <= float(np.float32(collision_envelope))
```

That still fails on the next representable float above the contract, and still catches the
defect such a witness exists for — the NSC default envelope of 0.03 silently restored, which
misses by three orders of magnitude. The same applies to any floor/terrain body whose envelope
decides how far above the surface bodies appear to "land". Double-valued quantities
(`ChVector3d` positions, masses, spawn gaps) round-trip exactly and need no such tolerance.

**This is a per-MODEL fact, and the inverted mistake costs the same iteration.** The float32
image above is what `ChCollisionModel::GetEnvelope()` returns. The *static* pair
`ChCollisionModel.GetDefaultSuggestedEnvelope()/GetDefaultSuggestedMargin()` round-trips as an
exact double: `SetDefaultSuggestedEnvelope(2.0e-4)` reads back `0.0002`, while
`float(np.float32(2.0e-4))` is `0.00019999999494757503` — strictly *below* the literal. So
`assert env_read <= float(np.float32(envelope))` on the static getter is unsatisfiable by
construction and can reject a valid build before the first step.
Read back whichever getter you actually called, and when you are asserting the statics use a
relative bound instead:

```python
contract_tol = 1.0e-6   # tolerates both a double and a float32 round-trip
assert chrono.ChCollisionModel.GetDefaultSuggestedEnvelope() <= envelope * (1.0 + contract_tol)
```

It still fails loudly on the 0.03 / 0.01 NSC build defaults, which is the whole point of the
witness.

## Sphere-vs-cylinder has NO analytic narrow phase — a wrapped load path silently carries half

PyChrono 10.0 registers **no** sphere-cylinder collision algorithm. Chrono's own is present in
source and commented out, `src/chrono/collision/bullet/ChCollisionSystemBullet.cpp:41`:

```cpp
// custom collision for cylinder-sphere case, for improved precision
////cbtCollisionAlgorithmCreateFunc* m_collision_sph_cyl = new cbtSphereCylinderCollisionAlgorithm::CreateFunc;
```

So every sphere/cylinder pair falls through to the generic `cbtConvexConvexAlgorithm` (GJK+EPA).
A Bullet sphere is a *point with margin = radius*, so this is point-vs-shrunk-cylinder GJK: once
the point is inside the core there is no separating axis and the contact comes out of EPA's
inherited simplex. **The outcome depends on simplex history, not on geometry.** By contrast
sphere-sphere dispatches analytically and unconditionally (`cbtDefaultCollisionConfiguration.cpp:267`),
while sphere-box sits behind a disabled `#ifdef USE_BUGGY_SPHERE_BOX_ALGORITHM`.

An elastic band example wrapped a 132-node mass-spring rubber band over two cylindrical fingertips and lost
**eight iterations** to this. Thirty nodes were seated against the cylinder at gap 0 inside a
2.0e-4 envelope; `sys.GetNumContacts()` returned **12**. Only the apex column paired on all three
rows — immediate neighbours with *identical* build gap (-5.00e-05), identical distance-to-axis
and identical seating paired one row or none. The wrap delivered `2T*sin(alpha/2)` with alpha
around 57 deg instead of 180, i.e. **half the intended load**, which drove the fingers apart,
over-stretched the loop, split the strand tensions 2.93:1 and finally unwrapped the band.

The fix is to make the load-bearing curved surface a **chain of collision spheres** (visual shape
unchanged, so nothing moves on camera):

```python
# COLLISION: sphere chain, never a cylinder, wherever a wrap must carry load
for k in range(n):
    body.AddCollisionShape(chrono.ChCollisionShapeSphere(mat, r),
                           chrono.ChFramed(chrono.ChVector3d(0, y0 + k * dy, 0), chrono.QUNIT))
```

Pitch is bounded by the scallop between consecutive spheres, which must stay under whatever
radial interference seats the contact: `dy <= 2*sqrt(2*r*delta - delta**2)`. At r = 9 mm and
delta = 50 um the limit is 1.895 mm; 1.5 mm gave a 31.3 um scallop. Result: 12 contacts -> **122**,
delivered force 1.10 N -> 2.36 N against 2.24 N applied, strand split 2.93:1 -> 1:1.

Two corollaries worth as much as the fix:

- **A static build check cannot see this.** The build-equilibrium witness summed *bond* forces and
  passed at a 0.011% miss while the *contact* set delivering them was half-populated. If a witness
  classifies contact by a radius of its own (`r_eff + 5e-4`, 13x the worst real gap) it certifies
  reactions the solver never created. Classify a node as load-bearing only when its gap is <= 0
  against the real surface, and cross-check `sys.GetNumContacts()` against the seated count.
- **Jostling can mask it.** An earlier test of this configuration passed the wrap witness at 12 hooked nodes
  purely because the finger rang at 5 Hz and continually reshuffled the GJK simplices, destroying
  and recreating pairs. Adding a damper froze that history and the same six contacts persisted to
  failure. A wrap that only holds while something vibrates is not holding.

**Why there is no linter rule for this.** It was attempted and withdrawn. Both the broken and
the corrected scripts build collision spheres inside a loop (so the literal call-site count
is 2-3, not the runtime 15-132) and both legitimately keep `ChCollisionShapeCylinder` elsewhere —
the broken one on the load-bearing fingertip, the fixed one only on rims and a non-contacting
phalanx. Any grep that fires on the first also fires on the second. The distinction is *which*
surface carries the wrap load, which is semantic, so this one is caught by reading the skill, or
by the `sys.GetNumContacts()`-vs-seated-count cross-check in [audits](audits.md), not by the linter.

## The DEFAULT envelope/margin destroys a small indoor room — set both before the first body

Chrono's build defaults on this runtime are envelope **0.03 m** and margin **0.01 m**
(read them back with `GetDefaultSuggestedEnvelope()` / `GetDefaultSuggestedMargin()`).
Those are sized for vehicle/terrain scenes. In a 3 m room they are catastrophic, and the
failure does NOT look like a contact bug — it looks like the solver exploding:

`modern_minimalist_bedroom` iteration_000 never set them and its 0.8 s settle diverged to
**1.1e20 m**, with 40+ bodies UNSTABLE and tilts of 50-90 deg. Two distinct mechanisms, both
invisible to the AABB spawn-overlap check (which passed, reporting NONE):

- **The envelope invents contacts across every intended gap.** A 0.03 m envelope bridges a
  3 mm prop drop-in and a 20 mm door jamb/floor gap. The clearest witness: `door_leaf`,
  touching nothing and held by one revolute to a fixed wall, still reached 1.79e14 m.
- **A shape thinner than the margin explodes.** The 0.01 m margin was thicker than the rug's
  collision slab; the rug and both slippers were among the worst offenders.

The tell is in the settle table: the bodies that SURVIVED were exactly those with no thin
shape and no envelope-invented pair (`storage_basket`, `floor_lamp`, both `rolled_blanket`s,
`shelf_vase`). If most of a scene is unstable but a handful of chunky, well-separated bodies
are clean, suspect the envelope before you touch masses, `time_step` or the solver.

```python
chrono.ChCollisionModel.SetDefaultSuggestedEnvelope(0.001)
chrono.ChCollisionModel.SetDefaultSuggestedMargin(0.001)
```

Call both BEFORE any body is created — a model already built keeps the values it was built
with. Scale the pair to the scene: the envelope must stay well under your smallest intended
gap, and the margin under your thinnest collision shape.

**But AFTER `ChSystemNSC()` — the constructor overwrites both statics.**
`ChSystemNSC`'s constructor itself calls `SetDefaultSuggestedEnvelope(0.03)` /
`SetDefaultSuggestedMargin(0.01)` (`src/chrono/physics/ChSystemNSC.cpp:32`), and every model
copies the static at construction time (`model_envelope = (float)default_model_envelope`,
`src/chrono/collision/ChCollisionModel.cpp:28`). So the "set it first, before anything" reading
is a trap: values set before the system are silently reverted to the 30x defaults, and the
first body picks those up. Verified on this runtime — 0.001/0.001 before the system, **0.03/0.01
immediately after `ChSystemNSC()`**, 0.001/0.001 after re-setting. The one correct window is
**after the system is constructed and before the first body**:

```python
sys = chrono.ChSystemNSC()
chrono.ChCollisionModel.SetDefaultSuggestedEnvelope(0.001)   # ChSystemNSC ctor restored 0.03
chrono.ChCollisionModel.SetDefaultSuggestedMargin(0.001)     # ChSystemNSC.cpp:32
```

The read-back assert above (`GetEnvelope() <= float(np.float32(...))`) is what catches the
wrong order — in a collision envelope example it fired on the first body and cost one iteration rather than a
silently corrupted bounce sequence. Keep the assert; fix the ordering.

Related: SMC's explicit contact response is stable only for `dt < 2*sqrt(m/k)`. On ~0.05 m
patches with `young_modulus 1e7` the stiffness is of order 1e6 N/m, so a 0.25 kg slipper caps
`dt` at 1.0e-3 s. A `time_step` sitting exactly on that limit has no margin for the stiffer
pairs in the same scene; the run above moved to 2.0e-4 (5x). Pin the contact material
explicitly rather than inheriting it, so the bound is computable at plan time.

## A convex HULL vs boxes loses the flat-on-flat torque path — six per-flat boxes carry it

A hex bolt head built as one `ChCollisionShapeConvexHull`, gripped by six box socket
walls, **free-spins and then wedges**. Measured by construction + `ComputeCollisions()`
alone (no stepping), the same head/socket pair at four relative yaws:

| rel. yaw | hull head: n / min dist / max z-arm | 6-box head: n / min dist / max z-arm |
|---|---|---|
| 0°  | 2 / +6.00e-04 m / 0.00000 m | 48 / +2.17e-04 m / 0.01089 m |
| 4°  | 1 / +6.03e-04 m / 0.00008 m | 24 / -4.75e-04 m / 0.00958 m |
| 14° | **0 contacts** | 24 / -1.79e-03 m / 0.00609 m |
| 22° | **0 contacts** | 24 / -2.38e-03 m / 0.00317 m |

The hull narrowphase reports the socket 0.6 mm *away* out to 10° when the parts are
already touching, **vanishes entirely at 14° and 22°**, and yields a z-moment arm of
1e-4 m against the 1.04e-2 m the flats owe — 200×. In the run this looked like a
drive fault, not a collision fault: the tool free-spun to `grip_lag` -0.4238 rad (19×
the 0.0222 rad geometric backlash) while the bolt sat on pure gravity creep, then
jammed 5° short of the 30° hex dead centre and rang at ±0.4 rad for the rest of the
run. It cost a full record iteration.

**Rule: when a prismatic part transmits TORQUE through its flats, collide it as one
box per flat, not as a hull.** Their union is provably the same prism, and take-up
then measures the geometric backlash (0.021 rad vs 0.0222 predicted). Assert the
per-flat engagement at build time — count contacts and the worst-case z-moment arm at
several relative yaws — rather than trusting the shape you declared.

Corollary, same run: **do not hand-shrink a convex hull by the collision margin.**
`ChCollisionModelBullet::InjectConvexHull` already applies it
(`ChCollisionModelBullet.cpp:364`), unlike `cbtBoxShape` — so a manual pre-shrink is a
SECOND 0.2 mm shrink. The margin asymmetry is real (`cbtConvexHullShape.cpp:58` does
not shrink, `cbtBoxShape.h:44` does), which is exactly why hand-correcting it is
tempting and wrong at the Chrono layer.

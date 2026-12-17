# Reference: Gear and Epicyclic Trains

Part of the joints skill — read when the mechanism has meshing gears, a gear train, a planetary/epicyclic set, or a pulley/synchro-belt. The SKILL.md core carries the summary; this file is the authoritative full procedure.

## Single mesh

Gear train (ground-truth topology). One `ChLinkLockGear` per meshing pair:

```python
gear = chrono.ChLinkLockGear()
gear.Initialize(gearA, gearB, chrono.ChFramed())
gear.SetFrameShaft1(chrono.ChFramed(chrono.VNULL, chrono.QuatFromAngleX(-m.pi/2)))
gear.SetFrameShaft2(chrono.ChFramed(chrono.VNULL, chrono.QuatFromAngleX(-m.pi/2)))
gear.SetTransmissionRatio(radA / radB)   # ratio of the two meshing gears
gear.SetEnforcePhase(True)               # keep teeth phased
sys.AddLink(gear)
```

## Gear-body orientation

Gear-body ORIENTATION (controls the rendered pose, must match truth). A gear body's
spin axis, its `ChLinkLockGear` shaft-frame axis, and its revolute/motor hinge axis must
ALL be the SAME physical axis. The ground truth builds each gear cylinder with `ChAxis_Y`
and then lays the disc into the meshing plane with `SetRot(QuatFromAngleX(m.pi/2))` (the
cylinder axis goes local Y to world Z), pairs it with shaft frames `QuatFromAngleX(-m.pi/2)`,
and frames the camera onto that plane (e.g. `vis.AddCamera(chrono.ChVector3d(12, 15, -20))`):

```python
g = chrono.ChBodyEasyCylinder(chrono.ChAxis_Y, rad, thick, 1000, True, False, mat)
g.SetPos(chrono.ChVector3d(x, 0, z))
g.SetRot(chrono.QuatFromAngleX(m.pi/2))   # REQUIRED: lay the disc so its axis is world Z (gears spin in the XY plane)
```

OMITTING the body `SetRot` leaves the disc spinning about world Y, so the whole gear set
renders rotated 90 deg from truth (discs face up instead of toward the camera) even though
the kinematics still run. Set it on every gear body, and put the camera where it looks at
the gear plane.

## Epicyclic / planetary set

Epicyclic / planetary set: COMPOSE it from the rules below, do not paste a fixed demo.
A planetary set has four member roles, SUN (central, external teeth), PLANET (orbits the
sun), RING (outer, internal teeth), CARRIER (arm holding the planet axle); any one may be
fixed, driven, or output. Assemble whatever the prompt describes from these primitives:

1. One `ChLinkLockGear` per CONTACTING pair. A planet touches TWO members (the sun
   externally and the ring internally), so each planet adds TWO gear links, not one.
   Writing only the sun-planet link is the usual "missing mesh" bug.
2. Internal-vs-external is a property OF THE MESH, set on that link: an internal (ring)
   mesh sets `link.SetEpicyclic(True)`; an external mesh leaves it default and uses
   `link.SetEnforcePhase(True)`. `SetEpicyclic` is NOT a "this whole system is planetary"
   switch and never goes on the external sun-planet mesh. Per-mesh transmission ratio is
   `SetTransmissionRatio(rad_of_shaft1 / rad_of_shaft2)`: external sun-planet =
   `radSun/radPlanet`; internal planet-ring = `radPlanet/radRing` (truth uses
   `radB/radC` with `radC = 2*radB + radA`).
3. Carrier topology: the planet's revolute attaches it to the CARRIER (not to ground);
   the carrier has its own revolute to the truss/ground. The sun and ring revolute to (or
   are fixed on) the truss. So the planet axle moves with the carrier.
   ```python
   rev_planet  = chrono.ChLinkLockRevolute(); rev_planet.Initialize(planet, carrier, frame_at_planet)
   rev_carrier = chrono.ChLinkLockRevolute(); rev_carrier.Initialize(carrier, truss, frame_at_origin)
   ```
4. A fixed ring can BE the truss itself (no separate ring body); then the internal mesh
   is planet-truss and the ring radius is implicit (for a sun/planet/ring set,
   `radRing = 2*radPlanet + radSun`; otherwise use the geometry the prompt gives).
5. The driver is whatever the prompt names (e.g. `ChLinkMotorRotationSpeed` on the sun
   against the truss).

So "two gears, epicyclic, fixed ring" composes to: sun + planet-on-carrier + an EXTERNAL
sun-planet `ChLinkLockGear` (`SetEnforcePhase`) + an INTERNAL planet-truss `ChLinkLockGear`
(`SetEpicyclic`). Drop the carrier or the internal mesh and it is no longer epicyclic.

Canonical demo reference (when the prompt just says "epicyclic gears" with no numbers,
reproduce the canonical `demo_MBS_gears` dressing rather than inventing values):
- Reference radii: sun `radA = 2`, planet `radB = 4`; ring `radC = 2*radB + radA`.
- The internal ring mesh offsets its SECOND shaft frame along the gear axis:
  `link_BC.SetFrameShaft2(chrono.ChFramed(chrono.ChVector3d(0, 0, -4), chrono.QUNIT))`
  (the ring's shaft sits behind the gear plane), while shaft1 uses the usual
  `QuatFromAngleX(-pi/2)`.
- "appropriate materials": dress the gear discs with a shared `ChVisualMaterial` texture
  (the demo uses `textures/pinkwhite.png` via `GetVisualShape(0).SetMaterial(0, vis_mat)`),
  and add a thin decorative shaft `ChVisualShapeCylinder(radA*0.4, 13)` on the sun so the
  rotation is visible. Truss box `(20,10,2)` at `(0,0,3)`, carrier bar `(8,1.5,1.0)`,
  gears at `z=-1`, camera `vis.AddCamera(chrono.ChVector3d(12, 15, -20))`.

## Projected integrator

Gear / pulley constraint scenes need the projected integrator for stable meshing,
set it once after building the system (every gear truth does this):

```python
sys.SetTimestepperType(chrono.ChTimestepper.Type_EULER_IMPLICIT_PROJECTED)
```

## Pulley / synchro-belt

Pulley / synchro-belt: `ChLinkLockPulley` (same shaft-frame + `SetEnforcePhase`
pattern as the gear link) couples two pulleys; add `ChVisualShapeLine` belt segments
to the truss for the visual belt.

## Two stability rules for gear/pulley trains

Two stability rules for gear/pulley trains (skipping them makes the solver diverge to
NaN, often only a few seconds in, so a quick run can look fine while the physics is wrong):
- The internal ring of an epicyclic set MUST be CONCENTRIC with the sun axis (ring body
  centered on the sun centre). An off-axis ring makes the internal mesh's center distance
  inconsistent and the train explodes. When the ring is the truss, center the truss on the
  sun.
- A gear/pulley whose spin axis is rotated away from Z (e.g. a bevel gear or a pulley
  rotated 90 deg about Z so it spins about world X) needs its revolute hinge about THAT
  SAME axis, NOT a `QUNIT` (Z) hinge. A hinge axis that disagrees with the gear/pulley
  coupling axis over-constrains the body and drives the system to NaN. Match the revolute
  frame's axis to the body's actual spin axis.

## Canonical dressing extras (gear demos)
- Pass the shared `mat = chrono.ChContactMaterialNSC()` to EVERY `ChBodyEasy*` ctor (truth does,
  even though gears mesh kinematically).
- Do NOT override gravity — truth keeps the default (no `SetGravitationalAcceleration` call).
- Window: `SetWindowSize(1024, 768)`, title `'Gears and pulleys'`.

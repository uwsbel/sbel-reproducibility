# Contact: construction

Read when: Material/shape constructor or visual-material signatures beyond the entry fast path.

These detailed cases retain the original measured recipes. Their numeric examples
are not permission to change user-owned plan values. Relative `reference/` paths
refer to `skills/feature/contact/`. Current repo and entrypoint hard rules take
precedence over historical examples.

## Fast path

The entry fast path — enable the collision system once, build a material whose type
matches the system, attach it to every colliding body — lives in the [entry skill](../SKILL.md) with
plan-bound variables. It is not repeated here: the literal `0.6 / 0.1` friction and
restitution that this file used to show were example values, never a selection.

## Core rules

### NSC vs SMC — pick the system, then the material

- Rigid/hard impacts (balls, blocks): **NSC**
- Many simultaneous contacts (granular): **NSC**
- Soft/compliant contacts: **SMC**
- Need continuous force (no impulsive): **SMC**
- **Exception — momentum transfer along a contacting chain** (Newton's cradle,
  a line of touching balls): **SMC Hertzian**, never NSC. NSC treats the struck
  row as one *simultaneous* rigid-impulse problem, which is degenerate (multiple
  momentum-conserving solutions) — even at restitution 0.99 the far ball reaches
  only ~77% of the input amplitude, with extra decay and inner-ball jiggle. SMC's
  finite stiffness spreads each impact over many timesteps, so the blow propagates
  as a *sequential compression wave* → crisp one-in/one-out (~96% transfer).
  Friction is nearly irrelevant here — impacts are head-on/central, so there is
  no tangential velocity. Recipe: [Momentum-transfer chains (Hertzian SMC)](smc.md#momentum-transfer-chains-hertzian-smc).

Then match the material to the system — mixing them causes silent errors or crashes:

- **NSC**: `ChSystemNSC` uses `ChContactMaterialNSC`
- **SMC**: `ChSystemSMC` uses `ChContactMaterialSMC`

### Required: enable the collision system

The collision system must be enabled once before any collision bodies are stepped
(owned by [system](../../../baseline/system/SKILL.md)):

```python
sys.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
```

### Contact material recipes

NSC material (friction + restitution):

```python
friction = float     # friction coefficient
restitution = float  # restitution coefficient
mat = chrono.ChContactMaterialNSC()
mat.SetFriction(friction)
mat.SetRestitution(restitution)
```

SMC material (friction; optional stiffness):

```python
friction = float  # friction coefficient
mat = chrono.ChContactMaterialSMC()
mat.SetFriction(friction)
# mat.SetYoungModulus(2e7)   # optional
# mat.SetPoissonRatio(0.3)   # optional
```

### Attaching collision to bodies

NSC easy bodies pass the material straight to the factory:

```python
# Sphere
sph_radius = float   # sphere radius [m]
sph_density = float  # sphere density [kg/m³]
sphere = chrono.ChBodyEasySphere(sph_radius, sph_density, True, True, mat)
sphere.SetPos(chrono.ChVector3d(x, y, z))
sys.Add(sphere)

# Box
box_sx = float      # box width [m]
box_sy = float      # box height [m]
box_sz = float      # box depth [m]
box_density = float # box density [kg/m³]
box = chrono.ChBodyEasyBox(box_sx, box_sy, box_sz, box_density, True, True, mat)  # visualize, collide
sys.Add(box)

# Cylinder
cyl_radius = float   # cylinder radius [m]
cyl_height = float   # cylinder height [m]
cyl_density = float  # cylinder density [kg/m³]
cyl = chrono.ChBodyEasyCylinder(chrono.ChAxis_Y, cyl_radius, cyl_height, cyl_density, True, True, mat)  # visualize, collide
sys.Add(cyl)
```

The two booleans in `ChBodyEasy*` constructors are `visualize` and `collide`,
NOT `fixed`. For immovable collision bodies such as ground, walls, platforms,
or supports, call `body.SetFixed(True)` explicitly before adding the body to the
system.

SMC manual body — embed the material in an explicit collision shape:

```python
mass = float    # body mass [kg]
radius = float  # collision sphere radius [m]
body = chrono.ChBody()
body.SetMass(mass)
body.SetPos(chrono.ChVector3d(x, y, z))

# Add collision shape (SMC material embedded in shape)
shape = chrono.ChCollisionShapeSphere(mat, radius)
body.AddCollisionShape(shape)
body.EnableCollision(True)

# Add visual shape separately
sphere_vs = chrono.ChVisualShapeSphere(radius)
sphere_vs.SetTexture(chrono.GetChronoDataFile("textures/bluewhite.png"))
body.AddVisualShape(sphere_vs)

sys.AddBody(body)
```

## Traps that read as wrong physics

The narrow contact behaviours that produce a clean exit and a physically wrong-looking
result each live with their ingredient now — check the list against what your scene
actually contains:

- a round body that never stops, a wheel that chatters on a box road, resting-load
  ripple → [rolling](rolling.md)
- a thin shape, a curved contact path, a tiled floor, envelope/margin getters → [geometry](geometry.md)
- a from-rest release that is ejected, a bounce lower than the setter → [impacts](impacts.md)
- a switched-on force, a pusher that cancels itself, a linked pair that also collides →
  [pushing](pushing.md)
- SMC stiffness/damping arithmetic and mass-ratio traps → [SMC](smc.md)

## Allowed API

- Materials: `ChContactMaterialNSC`, `ChContactMaterialSMC`
  (`.SetFriction`, `.SetRestitution`, `.SetRollingFriction`, `.SetSpinningFriction`
  — the last two in METRES, and required for any round body that must come to rest;
  SMC also `.SetYoungModulus`, `.SetPoissonRatio` — and `.SetRestitution` there sets
  contact damping, not an impulse ratio).
- Collision shapes: `ChCollisionShapeSphere(mat, radius)`,
  `ChCollisionShapeBox(mat, sx, sy, sz)` — attach at an offset with
  `body.AddCollisionShape(shape, chrono.ChFramed(pos, rot))`.
- Easy bodies: `ChBodyEasySphere`, `ChBodyEasyBox`, `ChBodyEasyCylinder`.
- Body methods: `body.EnableCollision(True)`, `body.AddCollisionShape(shape)`.
- System: `sys.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)`;
  SMC only: `sys.SetContactForceModel(chrono.ChSystemSMC.Hertz)` (nested enum).
- Visual material on a contact body:

```python
vis_mat = chrono.ChVisualMaterial()
vis_mat.SetKdTexture(chrono.GetChronoDataFile("textures/concrete.jpg"))
body.GetVisualShape(0).SetMaterial(0, vis_mat)
```

Full authoritative contract: [API](api.md).

## Reference

- [API](api.md) — allowed classes / methods / canonical examples.


# fea — beam / cable families

Part of the fea skill — read when building Euler-Bernoulli, IGA/Cosserat, or ANCF
cable beams (section class + builder + section properties).

PyChrono has several beam families (class names unchanged 9.0.x → 10.0); the
section class and builder must match.

| Beam type | Section class(es) | Builder | Notes |
|---|---|---|---|
| Euler-Bernoulli | `fea.ChBeamSectionEulerAdvanced` | `fea.ChBuilderBeamEuler` | stiff straight beams (cantilever, buckling vertical/crank beams) |
| IGA (Cosserat) | `fea.ChBeamSectionCosserat(inertia, elasticity)` | `fea.ChBuilderBeamIGA` | rotor/large-rotation beams; `BuildBeam` takes an extra `order` arg |
| ANCF cable | `fea.ChBeamSectionCable` | `fea.ChBuilderCableANCF` | flexible cables under gravity; sparse-QR solver |

## Euler section: `ChBeamSectionEulerAdvanced`

```python
sec = fea.ChBeamSectionEulerAdvanced()
sec.SetAsCircularSection(diameter)          # OR SetAsRectangularSection(wy, wz)
sec.SetDensity(density)                     # e.g. 2700 (aluminium), 500-700 (wood)
sec.SetYoungModulus(E)                      # e.g. 73e9 Pa
sec.SetShearModulusFromPoisson(0.3)         # preferred — derives G from Poisson nu
sec.SetRayleighDamping(0.000)
```

`SetShearModulusFromPoisson(nu)` is the truth idiom; `SetShearModulus(G)` is also
valid if you have G directly.

## IGA / Cosserat section: `ChBeamSectionCosserat`

Build inertia + elasticity, then combine. For a hollow circular rotor shaft:

```python
minertia = fea.ChInertiaCosseratSimple()
minertia.SetDensity(7800)
minertia.SetArea(area)
minertia.SetIyy(Iyy); minertia.SetIzz(Izz)

melasticity = fea.ChElasticityCosseratSimple()
melasticity.SetYoungModulus(210e9)
melasticity.SetShearModulusFromPoisson(0.3)
melasticity.SetIyy(Iyy); melasticity.SetIzz(Izz); melasticity.SetJ(J)

msection = fea.ChBeamSectionCosserat(minertia, melasticity)
msection.SetCircular(True)
msection.SetDrawCircularRadius(beam_ro)   # SetAsCircularSection would OVERWRITE Iyy/Izz/J
```

(`ChInertiaCosseratSimple`/`ChElasticityCosseratSimple` also support
`SetAsRectangularSection(wy, wz, density)` / `SetAsRectangularSection(wy, wz)`, as
in the buckling demo.)

Build with the IGA builder (note the trailing `order` argument):

```python
builder = fea.ChBuilderBeamIGA()
builder.BuildBeam(mesh, msection,
                  n_spans,
                  chrono.ChVector3d(0, 0, 0),     # A
                  chrono.ChVector3d(beam_L, 0, 0), # B
                  chrono.VECT_Y,                   # suggested section Y direction
                  order)                           # 1 = linear, 3 = cubic
```

## ANCF cable section: `ChBeamSectionCable`

```python
sec_cable = fea.ChBeamSectionCable()
sec_cable.SetDiameter(0.015)
sec_cable.SetYoungModulus(0.01e9)
sec_cable.SetRayleighDamping(0.000)

builder = fea.ChBuilderCableANCF()
builder.BuildBeam(mesh, sec_cable, 10,
                  chrono.ChVector3d(0, 0, -0.1),   # A
                  chrono.ChVector3d(0.5, 0, -0.1)) # B  (no up-vector / order args)
```

Use the sparse-QR solver + `ChTimestepperEulerImplicitLinearized` (see Solver
Selection in `SKILL.md`) for ANCF cable.

## ANCF cable: the axial force law is Green-Lagrange, and a closed loop needs no builder

`ChElementCableANCF` stores strain as **Green-Lagrange**, not engineering strain
(`src/chrono/fea/ChElementCableANCF.cpp:512`, `double strain = 0.5 * (Nd_d.dot(Nd_d) - 1);`,
with `ShapeFunctionsDerivatives` dividing by `GetRestLength()`). Differentiating
`U = 0.5*E*A*integral(eps_GL^2)dx` for a uniformly stretched element gives the delivered
axial force

```python
lam  = el.GetCurrLength() / el.GetRestLength()   # stretch ratio
eps  = 0.5 * (lam**2 - 1.0)                      # Green-Lagrange
axial = E * A * eps * lam                        # NOT E*A*eps, and NOT E*A*(lam-1)
```

Sizing a modulus from engineering strain instead is silently wrong by a factor of
`lam*(lam+1)/2` — at 72 % stretch that is 1.7x, so a band planned for 4.4 N per strand
delivers ~10.3 N. Derive the modulus through this exact law, and pin the script's
tension channel to the same one function so a `GetMotorForce()` cross-check stays a real
falsifier rather than two spellings of the same assumption.

**Closed loops:** `ChBuilderCableANCF.BuildBeam` builds an open A→B chain and cannot
close it. Build a loop node-first instead, letting element `N-1` share the node-0 object:

```python
for i in range(N):
    el = fea.ChElementCableANCF()
    el.SetNodes(nodes[i], nodes[(i + 1) % N])
    el.SetRestLength(chord)      # builder normally does this; hand-set survives
    el.SetSection(sec_cable)     # ChElementCableANCF has no SetupInitial()
```

Two traps when asserting that closure. `ChNodeFEAxyzD` SWIG proxies compare `False`
under both `is` and `.this ==` even for the same underlying C++ node — test identity by
`GetNodeB().GetIndex() == node_ids[0]` (`mesh.AddNode` assigns a unique 1-based index).
And a polyline loop is chordally SHORTER than the curve it samples, so a rest-circumference
tolerance near machine epsilon is unsatisfiable; budget the chordal deficit (~1e-4 m at 60
elements on a 0.18 m loop) instead of rounding a per-element rest literal.

## Euler Beam Detail

No contact material for a free beam. A beam driven only by gravity,
constraints, and/or a motor (e.g. a Jeffcott rotor, cantilever, or buckling
column) needs no contact material and no collision surface; those are only
required when the beam must physically collide with a rigid body (see
[reference/constraints_contact.md](constraints_contact.md)).

### Section Properties

```python
sec = fea.ChBeamSectionEulerAdvanced()
sec.SetAsCircularSection(diameter)   # e.g., 0.10 for thin trunk, 0.25 for thick
sec.SetDensity(density)              # e.g., 500-700 kg/m³ for wood
sec.SetYoungModulus(E)               # e.g., 8e9-10e9 Pa for wood
sec.SetShearModulus(E * 0.35)        # typically ~35% of Young's modulus
sec.SetRayleighDamping(0.05)
```

### Building Beams

```python
mesh = fea.ChMesh()
mesh.SetAutomaticGravity(True)

up = chrono.ChVector3d(1, 0, 0)  # lateral reference direction

builder = fea.ChBuilderBeamEuler()
builder.BuildBeam(
    mesh, sec, n_elements,
    chrono.ChVector3d(x, y, z_start),   # start point
    chrono.ChVector3d(x, y, z_end),     # end point
    up,
)

# Fix the root node
builder.GetLastBeamNodes().front().SetFixed(True)

# Access tip node
tip = builder.GetLastBeamNodes().back()

sys.Add(mesh)
```

For the SWIG GC pitfall when indexing `GetLastBeamNodes()`, see `SKILL.md` Core rules.

## Pitfall: BuildBeam resets SetFixed (IGA/Euler builders)

Calling `ChBuilderBeamIGA.BuildBeam()` / `ChBuilderBeamEuler.BuildBeam()` a SECOND time
on the same builder (chaining beam segments) RESETS the first node's `SetFixed` flag, so a
root fixed between the two `BuildBeam` calls silently becomes free and the structure
free-falls. Fix: issue `root_node.SetFixed(True)` AFTER all `BuildBeam()` calls. To weld two
coincident `ChNodeFEAxyzrot` nodes use `chrono.ChLinkMateFix` (6-DOF); `fea.ChLinkMateFix`
does not exist and `ChLinkNodeNode` rejects xyzrot nodes.

## Pitfall: a curved Euler beam needs the rest rotation of its nodes

`ChElementBeamEuler` measures bending and twist from each node's rotation relative to the
element's own frame, and leaves those reference rotations (`q_refrotA/B`) at identity unless
they are set. On a straight beam whose node frames are aligned with the elements that is
right. On a helix, hook or ring it is not: the rest shape is read as a large built-in
bending and torsion, and the coil bursts open within a few frames (a hand-squeezed spring,
2.5 mm wire, 35 mm coil radius, pushed with about 25 N at zero compression).

Build it as the accepted spring did:

- Node frames: local X along the wire tangent, local Y carried from node to node by the
  smallest rotation between successive tangents (a rotation-minimising frame), so the
  section does not twist along the wire.
- For every element, the element frame (X along its chord, Y nearest the mean of the two
  nodes' Y) and each node's rest rotation expressed in it:
  `el.SetNodeAreferenceRot(q_ele.GetConjugate() * node_a.GetX0().GetRot())`, and the same
  for B. Then the curved rest shape carries no strain.
- About 12 straight elements per coil, `sec.SetArtificialJyyJzzFactor(1 / 50)` (the 1/500
  default leaves the twist of a thin wire nearly massless and very fast), a step of
  0.25 ms with `ChTimestepperEulerImplicitLinearized` and Pardiso.
- Rayleigh damping on a stiff thin wire stays tiny: beta 1e-5, alpha 0. Beta of 1e-4 or
  more, or beta 2e-3 with alpha 4, made the same spring explode; the HHT stepper also
  diverged on it.

Check it before anything moves: with no load, the largest node speed and the coil radius
must hold still for the first 0.1 s.

## Pitfall: welding mismatched-orientation FEA beam junctions diverges

Joining two separately-built FEA beams whose end-node frames point in DIFFERENT directions
(e.g. a horizontal beam meeting a vertical one) with an all-6-DOF weld (`ChLinkMateGeneric`
locking all coords, or a full `ChLinkMateFix`) imposes an impossible rotational lock and the
stiff solver diverges to NaN at step ~1. PIN the junction instead: lock translation, free
rotation — `mate.SetConstrainedCoords(True, True, True, False, False, False)`. Only weld
(`ChLinkMateFix`) nodes that are coincident AND share orientation. Also: NEVER subclass
`chrono.ChFunction` in Python (overriding `GetVal`) — the SWIG director segfaults when the
C++ solver calls back into it. For a time-varying command use a built-in instead:
`chrono.ChFunctionSetpoint` + `f.SetSetpoint(value, t)` once per step in the loop, or
`ChFunctionRamp` / `ChFunctionConst` / `ChFunctionSine` (e.g. `ChFunctionConstAcc` for a
motor angle law).

### SWIG GC pitfall (CRITICAL)

Must keep a reference to `GetLastBeamNodes()` before indexing. Without this, the SWIG temporary container is garbage-collected and node `shared_ptr`s become dangling, causing a segfault when `GetPos()` is called later.

```python
# CORRECT: store the container first
beam_nodes = builder.GetLastBeamNodes()
nodes = [beam_nodes[i] for i in range(beam_nodes.size())]

# WRONG: indexing into a temporary
node = builder.GetLastBeamNodes()[0]  # may segfault later
```

Also keep strong references to meshes, builders, sections, and contact surfaces in a dict or list to prevent premature GC.

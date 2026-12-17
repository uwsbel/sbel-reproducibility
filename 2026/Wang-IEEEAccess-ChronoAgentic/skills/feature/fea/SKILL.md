---
name: fea
description: Model deformable structures with Chrono's FEA module — beam (cantilever/breakable), IGA rotor, buckling column, ANCF cable, tetra soft-body, Kirchhoff-shell tablecloth. Read when the plan involves flexible/deformable bodies, breakable joints, or soft-body physics. Triggers — denting/crushing an aluminum can, permanent deformation, buckling, ChMesh, ChVisualShapeFEA, HHT timestepper, Pardiso MKL solver, ChBuilderBeam*, ChElementShellBST, FEA contact surfaces.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: mbs
  tier: feature
  set: skills
---

# Skill: Finite Element Analysis (FEA)

## Behavior selects the model

Denting, crushing, crumpling, buckling and bending objectives route here even when
the prompt does not name FEA. Thin metal cans require shell FEA or a justified
equivalent; permanent dents require plasticity and hardening, and tearing requires
damage/fracture. Read the [deformation contract](reference/deformation_contract.md)
before planning or implementing these responses. Verify that the chosen element
executes the required constitutive law; a class merely existing in Python is not
sufficient. Unavailable required behavior is a blocker, never a silent simplification.

One case leaves FEA: the end of a vehicle crushed in a crash. Its front structure is
solved as a single crush zone with a yield force, and Blender folds the car's mesh by the
solved crush length ([crush zone](reference/crush_zone.md), runs as
[`crush_zone.py`](reference/crush_zone.py)). The crush, the force and the deceleration are
solved; the shape of the folds is drawn. Chrono's shells have no yield law, so a
sheet-metal nose cannot fold and stay folded.

## Fast path

1. Select the element family and read its route below. Build the physical mesh inline
   with public APIs and register it with `sys.Add(mesh)`.
2. Match solver and timestepper to that family using
   [solver/timestepper recipes](reference/solver_timestepper.md). The FEA truth demos
   use `ChSystemSMC`; stiff beams/shells need a direct solver. **Stiff beams carrying
   SMC contact use EulerImplicitLinearized, not HHT**: contact remains explicit, so
   size its coefficients and step from the loaded contact inertia.
3. Preserve the plan's dimensions, material, loads and timestep. The values in
   [canonical anchors](reference/canonical.md) reproduce named demos; they are not
   permission to invent unspecified simulation parameters.
4. For beam builders, keep the `GetLastBeamNodes()` container alive before indexing;
   also retain meshes, builders, sections and contact surfaces. The exact SWIG pattern
   is in [beam construction](reference/beams.md).
5. For rendered FEA, read [headless rendering](reference/headless_render.md). OptiX
   does not draw `ChVisualShapeFEA` meshes; mirror solved state onto standard `ChBody`
   visual shapes. Render proxies never determine the physical trajectory. Follow the
   [render policy](../../baseline/render/SKILL.md) for the report-selected sensor
   backend and the authoritative process/barriers.

## Core rules

### World convention (Y-up)

These FEA truths are Y-up. Gravity is `(0, -9.81, 0)` (e.g. the rotor demo); do
**NOT** flip to a Z-up `(0, 0, -9.81)` gravity when REPRODUCING one of them. Many FEA
demos disable FEA gravity entirely (`mesh.SetAutomaticGravity(False)`) when the
result is a static/forced response.

A **new** scene may be built Z-up like the rest of this repo: the builders take an explicit
`up` vector, and a cantilever gives bit-identical tip deflection either way (verified — both
orientations returned the same `-0.02468 m`). Keep the orientation consistent with the rest of
the scene and pass `up` explicitly.

### Collision only when an FEA mesh must touch a rigid body

A pure jointed FEA scene (beam, rotor, buckling, cable — no rigid-body contact)
does **not** call `SetCollisionSystemType`. Add it only when an FEA contact
surface must collide with a rigid body (see [reference/constraints_contact.md](reference/constraints_contact.md)).

### Element family and construction

| Family | Section / builder | Read when selected |
|---|---|---|
| Euler-Bernoulli | `ChBeamSectionEulerAdvanced` / `ChBuilderBeamEuler` | [Beams](reference/beams.md), [supports and stiffness](reference/beam_validation.md) |
| IGA / Cosserat | `ChBeamSectionCosserat(inertia, elasticity)` / `ChBuilderBeamIGA` (`order` required) | [Beams](reference/beams.md), [supports and stiffness](reference/beam_validation.md) |
| ANCF cable | `ChBeamSectionCable` / `ChBuilderCableANCF` | [Beams](reference/beams.md) |
| Tetrahedral solid / Kirchhoff BST shell | `ChMeshFileLoader` / `ChElementShellBST` | [Solid and shell construction](reference/solid_shell.md) |
| ANCF shell: a plate, plank or sheet touched across its width | `ChElementShellANCF_3423` on a node grid | [Plate with face contact](reference/shell_plate.md), runs as [`shell_plank.py`](reference/shell_plank.py) |

- A beam or cable is a line and collides only along it. When something may land beside
  the centre line of a plank, rest on its edge or cross its face, model it as a shell with
  face contact ([Plate with face contact](reference/shell_plate.md)): a ball 90 mm off
  the centre line falls straight past a beam drawn 25 cm wide. The shell solves about
  eight times slower, so keep the beam when the load stays on the centre line.
- Beam supports and section orientation change stiffness silently: check the built
  rig against closed form. Straight simple supports need pin + roller; arches need
  the intended bending rotation without a free rigid-body roll.
- Derive damping from modal mass/frequency and the selected integrator, then gate
  the **delivered** decay or damping ratio; a declared coefficient is not evidence.
- Contact scenes need explicit FEA contact surfaces and a collision system. Size
  penalties from the loaded node/face inertia; do not copy rigid-body coefficients.
  Required folding self-contact must remain active with suitable adjacency filtering.
- A curved Euler beam (a coil spring, a hook, a ring) bursts open at t = 0 unless each
  element is told how its node frames sit in its own frame (`SetNodeAreferenceRot` /
  `SetNodeBreferenceRot`): otherwise the curved rest shape reads as built-in bending.
  See [curved Euler beams](reference/beams.md#pitfall-a-curved-euler-beam-needs-the-rest-rotation-of-its-nodes).
- A node cloud on a cable or thin beam is an energy pump with rigid-body contact values:
  Chrono damps every FEA contact as if the node weighed 1 kg, so against a node of
  1e-5 kg the damper throws it out faster than anything hit it (a tetherball reached 60 m/s
  from a 6 J hit). Size Kn and Gn from the node mass and assert `omega*dt < 1` at build:
  [node cloud contact](reference/constraints_contact.md#a-node-cloud-on-light-nodes-size-kn-and-gn-from-the-node-mass).
- For FEA mate fracture use `sys.RemoveLink(link)` and release the loading constraint
  in the same step. `SetBroken`/`SetDisabled` can diverge under HHT + Pardiso; the
  ANCF `ChLinkNodeNode` + sparse-QR exception is documented in the release reference.
- Keep the reaction wrench alive before reading its vector members. Never score
  permanent deformation from a binding name or a plausible image; verify dispatch,
  load/response and residual shape after unloading.

## Read only the relevant details

| Trigger | Reference and required decisions |
|---|---|
| Any selected element family | [Solver/timestepper](reference/solver_timestepper.md): exact calls, canonical steps, SMC exception |
| Beam / arch / rigid payload / stepped stem | [Beam validation](reference/beam_validation.md): section axes, supports, analytic checks, finite static settle and drift gates; [constraints](reference/constraints_contact.md) for payload attachment |
| Damping / settling / modal witness | [Damping](reference/damping.md): Rayleigh alpha/beta, rigid-mass dilution, ANCF damping, integrator contribution |
| FEA contacting rigid bodies | [Contact construction](reference/constraints_contact.md) and [contact stability](reference/contact_stability.md): sweep clearance, family filtering, mass stub and face timestep bound |
| A car, van or truck crumples against a barrier or another vehicle | [Crush zone](reference/crush_zone.md): not FEA; yield force from the deceleration, `rec.crumple` to show it |
| A plate or plank touched anywhere on its face | [Plate with face contact](reference/shell_plate.md): beam or shell, the verified shell construction, its cost, `rec.shell` to show it |
| Node penalty loads / brittle break | [Penalty and fracture](reference/penalty_and_fracture.md): node-mass sizing (~25 steps/contact cycle), load release, break ratio and visible fracture; [constraint release](reference/constraints_contact.md) for link/solver exceptions |
| Plasticity / permanent set / Python custom loads | [Plasticity](reference/plasticity.md): binding limitations, director dispatch, mesh-level return-map checks and mass/volume invariants |
| Cloth grasping | [Cloth](reference/cloth_grasping.md): mass, stable attachment and hybrid tether modes |
| Rigid body retained on a soft support | [Retention](reference/retention.md): fixed well geometry and reachable witnesses |
| Headless output / normal generation / diagnostic reporting | [Headless rendering](reference/headless_render.md): proxy pattern, finite normals and event guards |
| User explicitly requests a legacy visualization window | [Legacy visualization](reference/visualization.md): two-shape pattern and data/glyph types; the render policy still governs window permission |
| Exact signature or API inventory | [API contract](reference/api.md); use the selected runtime for uncertain signatures |
| Reproducing a named FEA demo | [Canonical anchors](reference/canonical.md) |

Code shape and the per-type output-form router are owned by
[code style](../../baseline/code_style/SKILL.md) and the plan-bound codegen context;
do not reread a codegen contract already present in that context.

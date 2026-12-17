# Objective-dependent solid deformation

Use this contract when a solid's shape change is scored or materially affects the
requested motion. Infer it from actions: a hammer denting an aluminum can, a can
crushed underfoot, a buckling column, or a bending board. Do not require it merely
because an intact rolling object is made of aluminum. Resolve ambiguous impact
intent and missing physical values in the existing batched plan clarification.

PLAN declares `physics.fea` under `## capabilities.required` and a fenced YAML
`## deformation` section. Each entry identifies one physical subject. Example
structure below is illustrative; angle-bracket values must be replaced with actual
plan parameters, API/function names, and quantitative witness references:

```yaml
subjects:
  - subject: can
    response: plastic
    formulation: shell
    mesh: can_mesh
```

`mesh:` is the ONE identifier-valued field in an `elastic` row, and it must be the bare
Python variable name of the `fea.ChMesh()` that is created, `.AddElement`-populated and
`sys.Add`-attached — `mesh: can_mesh`, never a description of how the mesh is built.
Plan-time `contract()` rejects a non-identifier value. Put the grid-generation description
in `parameters`.

**Why this is worth a rule.** A prose `mesh:` value used to pass every
PLAN gate — `contract()` only required a nonempty `<`-free string, and plan preflight reported
PASS. A cushion impact example caught
it ~10 min into a ~50 min solve only because CODEGEN reported it. `contract()` now rejects a
non-identifier `mesh:` at plan time, which is the cheapest place to catch it.

```yaml
    material_law: <installed elastoplastic law and hardening model>
    parameters: <geometry, wall thickness, density, E, nu, yield/hardening data, load>
    implementation: <element/material pair, coupling, contact and binding verification>
    self_contact: true
    constitutive_update: <exact called symbol attaching or executing plasticity>
    evidence: <load-displacement and strain witness IDs with bounds>
    unloading_evidence: <plastic-state and residual-shape witnesses after load removal>
```

`response` is `elastic`, `plastic`, or `fracture`. `formulation` is `shell`, `beam`,
`solid`, or `equivalent`; the latter additionally requires `justification` explaining
how the resolved continuum response matches the objective. Thin metal cans use
shells unless that justification supports an equivalent. `mesh` is the exact Python
expression assigned a `ChMesh`, populated through `AddElement`, and added to the
system via `Add`/`AddMesh`. These explicit operations make static checking possible.
For plastic/fracture responses, `constitutive_update` names an actual called function
or method (including its receiver), not prose or an import. It may attach a verified
built-in law or execute a validated constitutive update. An attachment call alone
never proves that the selected element performs plastic integration.

Permanent dents/crushed folds require plasticity and hardening; tearing also needs a
failure law. Verify the concrete element/material pair by RAG and live introspection,
then validate constitutive behavior at mesh level. Do not assume a class named
"plastic" is supported by an arbitrary element. A nonlinear elastic shell can buckle
but cannot by itself establish a permanent dent after unloading. Custom constitutive
updates must be stress-driven and validated, never target-shape pose assignments.

Declare self-contact true when folds can meet, and verify nonadjacent-face contact
without adjacent-face artifacts. With false, justify why the scored trajectory cannot
need it. Do not disable required fold contact to make a run stable. Preserve all
external contact required by the objective. If required capabilities cannot run,
record the specific blocker in the lifecycle journal; never silently substitute a
rigid body, softened elastic material, hinges, or visual deformation.

Physics review checks every subject, including those whose wording escapes the
conservative objective detector. Verify its own loaded mesh, constitutive coupling,
reaction/load versus deformation, time-step and mesh adequacy, and finite strain/state.
For permanent deformation, record plastic-state evolution and residual shape after
unloading against the plan's bounds. A stationary or damped shape under a held load
is not this evidence. Render proxies must follow solved nodes; visual review confirms
that the measured deformation is visible. Static checks cannot prove this coupling.

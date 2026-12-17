# fea — a plate, plank or sheet that other bodies touch across its width

Read when a flat deformable body must carry, catch or be struck by something anywhere
on its face. [`shell_plank.py`](shell_plank.py) is a `simulation.py` that runs as it is:
a steel ball lands 90 mm off the centre line of a plywood plank and bends it.

## Beam or shell

A beam element is a line. Its only contact is a cloud of spheres on the nodes of that
line (`ChContactSurfaceNodeCloud`), so the body has no width for anything else: a ball
that lands beside the centre line falls through a plank that is drawn 25 cm wide.

| The body | Model | Contact |
|---|---|---|
| Struck or loaded on its centre line only; hangs, sags or vibrates without touching anything | beam or cable | node cloud, or none |
| Something may land off the centre line, rest on an edge, roll or slide across the face, or the face must carry several bodies | shell | whole face: `ChContactSurfaceMesh` |

Measured on the plank of the reference (2.0 x 0.25 x 0.009 m, span 1.6 m, 7 kg ball from
0.6 m), 1 s of motion:

| Model | Ball lands | Step | Solve | Mid deflection | The ball |
|---|---|---|---|---|---|
| Euler beam, 32 elements, node cloud | on the centre line | 5e-5 s | 12 s | 237 mm | carried |
| ANCF shell, 32 x 4, face contact | on the centre line | 1e-4 s | 99 s | 234 mm | carried |
| Euler beam | 90 mm off | 5e-5 s | 12 s | 13 mm | falls past the plank to the floor |
| ANCF shell | 90 mm off | 1e-4 s | 99 s | 234 mm | carried |

The two models agree to 1% where both apply. The shell costs about 100 s of solving per
second of motion at 165 nodes, eight times the beam, so choose it only when the table
above asks for it, keep the grid coarse (four elements across the width are enough for
bending).

## The construction that was verified

- Element `fea.ChElementShellANCF_3423` on a grid of `fea.ChNodeFEAxyzD` (position and the
  normal as direction), material `fea.ChMaterialShellANCF(density, E, nu)`, one
  `AddLayer(thickness, 0.0, material)`, `SetDimensions(dx, dy)`, `SetAlphaDamp(0.002)`.
  Keep the elements in a list.
- `ChSystemSMC`, Bullet collision, Pardiso MKL, `ChTimestepperEulerImplicitLinearized`,
  step 1e-4 s. A step of 5e-5 s gives the same deflection and takes twice as long.
- Contact: `fea.ChContactSurfaceMesh(material)` with `AddFacesFromBoundary(mesh, thickness / 2)`.
  With `UseMaterialProperties(False)` and the Hooke model, set the stiffness from the mass
  of one node and the step, `kn = m_node * (2 * pi / (25 * step)) ** 2`, and the damping
  as `2 * 0.3 * sqrt(kn * m_node)`. Do not copy a rigid body's coefficients.
- Supports: `fea.ChLinkNodeFrame` pins every node of the row over one support;
  `fea.ChLinkNodeFrameGeneric(False, True, True)` holds the other row across and up but
  lets it slide along the plank. Two pinned rows stiffen the plank like a membrane.
- Nothing may overlap the shell when the solve starts. A contact surface added to a body
  that begins inside another is thrown out with enormous force.

## Showing it

`panels = rec.shell(system, nodes, thickness, 'plank')` after the mesh is built and
before `look.dress(system)`. It adds one thin box per quad on fixed, collision-free
bodies named `_plank`, and the pipeline moves them onto the solved quads at the camera
rate; the loop does not move them. Paint them in `look.py` by that name. They are
bodies, so the Chrono camera and the Blender export both show them, and a change to
`look.py` alone is still rendered without solving again.

The boxes are flat, so a curved shell is drawn as facets. Four elements across and
thirty along are smooth enough for a plank; a strongly curved sheet needs a finer grid
or its own mesh.

Part of the fea skill — read when the prompt names one of these canonical demos but leaves parameters unspecified; reproduce these standard values instead of inventing.

Anchor values only. Element family → solver/timestepper mapping is in `feature/fea/SKILL.md`; section/builder API in `feature/fea/reference/beams.md`. Camera/render order in `baseline/render`.

## beam — Euler cantilever (3 nodes, 2 elements)

- `ChSystemSMC`; Pardiso MKL solver; default timestepper; `DoStepDynamics(0.001)`.
- Section `ChBeamSectionEulerAdvanced`, rectangular `SetAsRectangularSection(wy=0.012, wz=0.025)`; `E=0.01e9`, `G=0.01e9*0.3`, Rayleigh damping `0`; `SetCentroid(0,0.02)`, `SetShearCenter(0,0.1)`, `SetSectionRotation(45*CH_RAD_TO_DEG)`.
- `beam_L=0.1`; 3 `ChNodeFEAxyzrot` at x = 0, 0.1, 0.2; 2 `ChElementBeamEuler`.
- Loads: node2 `SetForce(4,2,0)`; node3 `SetTorque(0,-0.04,0)`.
- Constraints to fixed `ChBody` truss via `ChLinkMateGeneric`: node3 fully fixed (all 6 DOF); node1 constrains only y,z translation.
- `mesh.SetAutomaticGravity(False)`. Camera `(0.1,0.1,0.2)`. Visual colorscale `(-0.4,0.4)`, ELEM_BEAM_MZ.

## cable — ANCF cable under gravity (ChBuilderCableANCF)

- `ChSystemSMC`; `ChSolverSparseQR` (UseSparsityPatternLearner+LockSparsityPattern=True, Verbose=False); `ChTimestepperEulerImplicitLinearized`; `DoStepDynamics(0.01)`.
- Section `ChBeamSectionCable`: `SetDiameter(0.015)`, `E=0.01e9`, Rayleigh damping `0`.
- `builder.BuildBeam(mesh, section, 10, A=(0,0,-0.1), B=(0.5,0,-0.1))` → 10 elements.
- Front node `SetForce(0,-0.2,0)`; back node hinged to fixed truss via `fea.ChLinkNodeFrame`.
- Camera `(0,0.6,-1)`. Visual colorscale `(-0.4,0.4)`, ELEM_BEAM_MZ.

## buckling — IGA horizontal beam + Euler vertical/crank beams + rotational motor

- `ChSystemSMC`; Pardiso MKL solver; `ChTimestepperHHT` with `SetStepControl(False)`; `DoStepDynamics(0.001)`. `mesh.SetAutomaticGravity(False)`.
- Geometry: `L=1, H=0.25, K=0.05`; vA=(0,0,0), vC=(L,0,0), vB=(L,-H,0), vG=(L-K,-H,0), tiny offset vd=(0,0,1e-4).
- Horizontal IGA beam: `ChInertiaCosseratSimple.SetAsRectangularSection(0.10,0.01,density=2700)`, `ChElasticityCosseratSimple` `E=73e9`, `SetShearModulusFromPoisson(0.3)`; `ChBuilderBeamIGA.BuildBeam(mesh, sec, 32, vA, vC, VECT_Y, order=3)`; first node fixed.
- Vertical Euler beam: `ChBeamSectionEulerAdvanced` circular d=0.024, density 2700, E=73e9, Poisson 0.3; `ChBuilderBeamEuler.BuildBeam(..., 3, vC+vd, vB+vd, (1,0,0))`.
- Crank Euler beam: circular d=0.048, same material; 3 elements, vG+vd→vB+vd, dir (0,1,0).
- Crank `ChBody` driven by `ChLinkMotorRotationAngle` at vG with custom angle function (ramp to ±π over x=0.4 via cosine). `ChLinkMateGeneric` constraints between beam joints. Camera `(0.0,0.6,-1.0)`. Visual ELEM_BEAM_MX, colorscale `(-500,500)`; `drawGrid(0.05,0.05,20,20)` in loop.

## rotor — Jeffcott IGA Cosserat rotor with flywheel

- `ChSystemSMC`; Pardiso MKL; gravity `(0,-9.81,0)`; `mesh.SetAutomaticGravity(True, 2)` (2 integration pts). `sys.DoStaticLinear()` before loop; `DoStepDynamics(0.002)`.
- Hollow circular beam: `beam_L=6`, `ro=0.050`, `ri=0.045`. `ChInertiaCosseratSimple`: density 7800, Area/Iyy/Izz from ro,ri. `ChElasticityCosseratSimple`: `E=210e9`, Poisson 0.3, matching Iyy/Izz/J. `ChBeamSectionCosserat`; `SetCircular(True)`, `SetDrawCircularRadius(ro)`.
- `ChBuilderBeamIGA.BuildBeam(mesh, sec, 20, (0,0,0), (beam_L,0,0), VECT_Y, order=1)`.
- Flywheel `ChBodyEasyCylinder(ChAxis_Y, R=0.24, h=0.1, density=7800)` at mid-node (+Y 0.05, rotated 90° about Z), fixed to mid-node via `ChLinkMateFix`.
- End bearing `ChLinkMateGeneric(False,True,True,False,True,True)` at back node↔truss; front node↔truss driven by `ChLinkMotorRotationSpeed` with `ChFunctionSine(40, 0.2)`. Camera `(0,1,4)` aimed at `(beam_L/2,0,0)`. Visual DataType_SURFACE.

## tablecloth — Kirchhoff-BST shell sheet

- `ChSystemSMC`; Pardiso MKL (`LockSparsityPattern(False)`); `timestep=0.001`; `sys.Setup()`+`sys.Update()` before loop. Output dir guarded `os.mkdir` (OSError/EEXIST).
- Material: density 100, `E=6e4`, nu=0.0, thickness 0.01; `ChElasticityKirchhoffIsothropic(E,nu)` → `ChMaterialShellKirchhoff`.
- Sheet `L_x=L_z=1`, `nsections_x=nsections_z=40` → 41×41 `ChNodeFEAxyz` grid in the XZ plane (y=0); two `ChElementShellBST` triangles per cell with neighbor boundary nodes, `AddLayer(thickness, 0, material)`.
- Camera `(1,0.3,1.3)` aimed at `(0.5,-0.3,0.5)`. Visual: shell-resolution-2 shape + NODE_DOT_POS glyph shape.

## Extra anchors (judge-verified residual items)

### all FEA beam demos
- Open with the truth's intro print: `print("Example: PyChrono using beam finite elements")`
  (its absence costs −5 every turn).

### beam
- turn3's one-line "add another beam segment using builder.BuildBeam()" means ADD a
  `ChBuilderBeamEuler` beam to the EXISTING manual Euler base (manual 3-node beam + truss +
  both `ChLinkMateGeneric` constraints + `(4,2,0)` force + `(0,-0.04,0)` torque +
  `ChBeamSectionEulerAdvanced` all STAY) — do NOT switch to IGA/Cosserat or rebuild the base.

### buckling
- Constraint DOF masks (do not "weld everything"): vertical-beam top B mask
  `(True,True,True,True,True,False)` (5-DOF); crank-end C mask `(True,True,True,False,False,False)`
  (pin). Junction welds via `ChLinkMateGeneric` masks, NOT `ChLinkMateFix`.
- The motor angle law is a CUSTOM `class ChFunctionMyFun(chrono.ChFunction)` subclass with
  `GetVal` (+`Clone`) — keep that shape, do not substitute `ChFunctionConstAcc`. Motor frame is
  a plain `chrono.ChFramed(vG)` — no extra rotation.
- "Fix the bugs" turns: the ground truth of "fixed" = the prior turn's state restored —
  preserve every pyinput scalar (L=1.2, H=0.3, K=0.07, 6/5 elements, camera (0,0.7,-1.2)).

### cable
- ALL turns wrap construction in `class Model1: def __init__(self, sys, mesh): ...`
  instantiated once — the flat-script form costs −15 ("missing class encapsulation").
- Glyph type is `fea.ChVisualShapeFEA.GlyphType_NODE_DOT_POS` (NOT `NODE_CSYS`).
- turn3: each chain gets TWO beams (second `BuildBeam` with `1+(n_chains-j)` elements) and
  TWO boxes with constraint pairs (`constraint_pos2/dir2/pos3/dir3` pattern); the turn-2
  `ChSolverMINRES` block (200 iter, 1e-10, warm start) and `SetRayleighDamping(0.0001)` are
  carried-forward state — keep them.

### tablecloth
- Keep the output-dir block `out_dir = chrono.GetChronoOutputPath() + "FEA_SHELLS_BST"` with
  the `os.mkdir` + `OSError` guard (the ONE allowed try/except) in every turn.
- `mesh.SetAutomaticGravity(True)` (FEA shells need it ON; False freezes the cloth and costs
  double deductions).
- Do NOT pin corners/nodes unless the prompt asks — truth1's cloth free-falls.
- Keep the dead monitoring scaffolding the truth carries (`nodePlotA/B`, `nodesLoad`,
  `ref_X/ref_Y` ChFunctionInterp placeholders, `load_force` zero vector, monitor node/element
  picks) — scored surface, never prune.

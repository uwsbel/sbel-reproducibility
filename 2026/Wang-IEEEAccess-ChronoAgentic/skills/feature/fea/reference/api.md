# fea — API contract

Part of the fea skill — read when you need the authoritative list of allowed FEA
classes, methods, and constants.

## API Contract

allowed_classes:
- fea.ChMesh
- fea.ChNodeFEAxyz
- fea.ChNodeFEAxyzrot
- fea.ChElementBeamEuler
- fea.ChBeamSectionEulerAdvanced
- fea.ChBuilderBeamEuler
- fea.ChBeamSectionCable
- fea.ChBuilderCableANCF
- fea.ChInertiaCosseratSimple
- fea.ChElasticityCosseratSimple
- fea.ChBeamSectionCosserat
- fea.ChBuilderBeamIGA
- fea.ChElasticityKirchhoffIsothropic
- fea.ChMaterialShellKirchhoff
- fea.ChElementShellBST
- fea.ChContinuumElastic
- fea.ChMeshFileLoader
- fea.ChContactSurfaceNodeCloud
- fea.ChContactSurfaceMesh
- fea.ChLinkNodeFrame
- chrono.ChLinkMateFix
- chrono.ChLinkMateGeneric
- chrono.ChTimestepperHHT
- chrono.ChTimestepperEulerImplicitLinearized
- chrono.ChSolverSparseQR
- chrono.ChVisualShapeFEA
- chrono.ChVisualShapeCylinder
- mkl.ChSolverPardisoMKL

allowed_methods:
- sec.SetAsCircularSection(diameter)
- sec.SetAsRectangularSection(wy, wz)
- sec.SetDensity(density)
- sec.SetYoungModulus(E)
- sec.SetShearModulus(G)
- sec.SetShearModulusFromPoisson(nu)
- sec.SetRayleighDampingAlpha(alpha); sec.SetRayleighDampingBeta(beta)  # PyChrono 10.0
- sec.SetDiameter(d)                      # ChBeamSectionCable
- minertia.SetArea(A); minertia.SetIyy(Iyy); minertia.SetIzz(Izz)
- melasticity.SetJ(J); melasticity.SetCircular(True); melasticity.SetDrawCircularRadius(r)
- mesh.AddNode(node); mesh.AddElement(element)
- mesh.SetAutomaticGravity(True)
- mesh.AddContactSurface(surface)
- mesh.AddVisualShapeFEA(vis)
- mesh.GetNumNodes()
- mesh.GetNumElements()
- builder.BuildBeam(mesh, sec, n, A, B, up_vect)          # Euler
- builder.BuildBeam(mesh, sec, n, A, B, VECT_Y, order)    # IGA (extra order arg)
- builder.BuildBeam(mesh, sec, n, A, B)                   # ANCF cable (no up/order)
- builder.GetLastBeamNodes()
- element.SetNodes(...); element.SetSection(sec); element.AddLayer(thickness, angle, material)
- node.SetForce(chrono.ChVector3d(...)); node.SetTorque(chrono.ChVector3d(...))
- node.SetFixed(True); node.Frame()
- fea.ChMeshFileLoader.FromTetGenFile(mesh, node_file, ele_file, material, center, scale)
- material.SetYoungModulus(E)
- material.SetPoissonRatio(nu)
- material.SetRayleighDampingBeta(beta)
- material.SetDensity(rho)
- ct.AddAllNodes(mesh, radius)
- contact_surf.AddFacesFromBoundary(mesh, thickness)
- hinge.Initialize(node, body)                 # ChLinkNodeFrame
- weld.Initialize(node, body)                  # ChLinkMateFix
- lnk.Initialize(body1, body2, False, frame1, frame2)
- lnk.SetConstrainedCoords(tx, ty, tz, rx, ry, rz)
- sys.RemoveLink(lnk)                       # FEA mate release; see constraints_contact.md
- reaction = lnk.GetReaction2(); M = reaction.torque.Length()  # hold the wrench
- lnk.SetBroken(True); lnk.IsBroken()         # ChLinkNodeNode + sparse-QR/ANCF exception only
- ts.SetStepControl(False)                     # ChTimestepperHHT (canonical-minimal)
- solver.UseSparsityPatternLearner(True); solver.LockSparsityPattern(True)
- sys.SetSolver(mkl.ChSolverPardisoMKL())
- sys.SetSolver(chrono.ChSolverSparseQR())
- sys.SetTimestepper(ts)
- sys.SetTimestepperType(chrono.ChTimestepper.Type_EULER_IMPLICIT_LINEARIZED)
- sys.Setup(); sys.Update(); sys.DoStaticLinear()
- vis.SetFEMdataType(chrono.ChVisualShapeFEA.DataType_...)
- vis.SetFEMglyphType(chrono.ChVisualShapeFEA.GlyphType_...)
- vis.SetColorscaleMinMax(lo, hi)
- vis.SetSymbolsThickness(0.006); vis.SetSymbolsScale(0.01)
- vis.SetSmoothFaces(True); vis.SetWireframe(False); vis.SetZbufferHide(False)
- vis.SetShellResolution(2)
- scale.setitem(row, col, value)

allowed_constants:
- chrono.ChTimestepper.Type_EULER_IMPLICIT_LINEARIZED
- chrono.ChVisualShapeFEA.DataType_ELEM_BEAM_MZ
- chrono.ChVisualShapeFEA.DataType_ELEM_BEAM_MX
- chrono.ChVisualShapeFEA.DataType_SURFACE
- chrono.ChVisualShapeFEA.DataType_NONE
- chrono.ChVisualShapeFEA.GlyphType_NODE_CSYS
- chrono.ChVisualShapeFEA.GlyphType_NODE_DOT_POS

## Pitfalls

- `chrono.ChVisualShapeFEA` exists in 10.0; `pychrono.fea.ChVisualShapeFEA` does not. OptiX does not render its mesh, so use the [headless mirror path](headless_render.md). The [legacy visualization recipe](visualization.md) retains constructor/shape details only for a user-requested window.
- Color range: `vis.SetColorscaleMinMax(lo, hi)` (two scalars). There is no `SetColormapRange(ChVector2d)`.
- Node↔body constraint name: it is `fea.ChLinkNodeFrame` (unchanged 9.0.x → 10.0), **NOT** the older `ChLinkPointFrame`. Use `chrono.ChLinkMateFix` to rigidly weld a node to a body.
- SWIG GC: always keep strong references to `GetLastBeamNodes()` containers, meshes, builders, sections, and contact surfaces. Failing to do so causes dangling pointers and segfaults.
- Solver: use `ChSystemSMC` + Pardiso MKL for stiff beams/shells; **ANCF** cable uses `ChSolverSparseQR` + `ChTimestepperEulerImplicitLinearized`. Iterative solvers (PSOR, etc.) diverge on stiff FEA. For stiff beams carrying SMC contact use EulerImplicitLinearized; read [solver pairing](solver_timestepper.md).
- **HHT without SMC contact** canonical-minimal: `ts = ChTimestepperHHT(sys); ts.SetStepControl(False); sys.SetTimestepper(ts)`. `SetAlpha`/`SetMaxIters`/`SetAbsTolerances` are OPTIONAL tuning, not in truth.
- Canonical FEA demos are Y-up: preserve `(0, -9.81, 0)` when reproducing them. New Z-up scenes may pass the builder up-vector explicitly; see [world convention](../SKILL.md#world-convention-y-up).
- FEA rendering: the OptiX sensor draws NOTHING for `ChVisualShapeFEA` — mirror FEA state onto `ChBody` proxies (`reference/headless_render.md`).
- Shells: call `sys.Setup(); sys.Update()` after building the mesh, before the loop.
- Timestep: `0.001` (stiff beams/shells), `0.002` (IGA rotor), `0.01` (ANCF cable); `5e-4` only if a scene diverges.
- Contact: FEA meshes need explicit contact surfaces (`ChContactSurfaceNodeCloud` or `ChContactSurfaceMesh`); they do not participate in collision by default.

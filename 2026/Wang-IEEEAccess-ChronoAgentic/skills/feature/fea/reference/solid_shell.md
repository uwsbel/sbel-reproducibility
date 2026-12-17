# fea — tetrahedral solid + Kirchhoff shell elements

Part of the fea skill — read when modelling soft deformable solids from TetGen
meshes or thin Kirchhoff-BST shells (cloth, plates, tablecloth).

## Tetrahedral Solid Elements

Create soft deformable bodies from TetGen mesh files.

### Material

```python
material = fea.ChContinuumElastic()
material.SetYoungModulus(0.5e6)        # soft rubber
material.SetPoissonRatio(0.4)
material.SetRayleighDampingBeta(0.01)
material.SetDensity(1200)             # kg/m³
```

### Loading from TetGen Files

```python
mesh = fea.ChMesh()
mesh.SetAutomaticGravity(True)

# Non-uniform scale via ChMatrix33d diagonal
scale = chrono.ChMatrix33d(1)
scale.setitem(0, 0, 5.0)    # X scale
scale.setitem(1, 1, 0.6)    # Y scale
scale.setitem(2, 2, 15.0)   # Z scale

fea.ChMeshFileLoader.FromTetGenFile(
    mesh,
    chrono.GetChronoDataFile("fea/beam.node"),
    chrono.GetChronoDataFile("fea/beam.ele"),
    material,
    chrono.ChVector3d(0, 0, 0.3),   # center position
    scale,
)

sys.Add(mesh)
```

## Shell Elements (Kirchhoff BST)

Thin shells (cloth, plates) use `ChElementShellBST` with a Kirchhoff material,
built node-by-node over a grid (see the tablecloth demo for the BST neighbour
stencil). Each element gets a layer via `AddLayer(thickness, angle, material)`.

```python
# Material: isotropic Kirchhoff elasticity wrapped in a shell material
melasticity = fea.ChElasticityKirchhoffIsothropic(E, nu)   # note spelling: Isothropic
material = fea.ChMaterialShellKirchhoff(melasticity)
material.SetDensity(density)

# ... build a grid of fea.ChNodeFEAxyz nodes, then per triangle:
ele = fea.ChElementShellBST()
ele.SetNodes(n0, n1, n2, boundary_1, boundary_2, boundary_3)  # 3 main + 3 neighbours (None at edges)
ele.AddLayer(thickness, 0, material)
mesh.AddElement(ele)
```

Shell scenes use the Pardiso MKL solver and must call `sys.Setup()` then
`sys.Update()` after building the mesh and before the loop. For shell
visualization set `vis.SetShellResolution(2)` on the surface visual shape.

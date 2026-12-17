# PyChrono 10.0: what the name check cannot tell you

`./check` reports every `pychrono` name that does not exist, with the closest match,
so renamed classes and methods need no list. These are the differences it cannot see.
The full 9.0 to 10.0 table is `pychrono_10_deltas.md` in this directory.

## Arguments

- `sens.ChCameraSensor` takes 6 to 13 positional arguments and no keywords: `(body,
  rate, pose, width, height, fov, samples, lens, use_gi, denoise, integrator, gamma,
  fog)`. The lens is `sens.CameraLensModelType_PINHOLE`. There is no setter for the
  integrator or for global illumination.
- Body forces go through an accumulator index: `i = body.AddAccumulator()` once, then
  `EmptyAccumulator(i)`, `AccumulateForce(i, force, point, local)`,
  `AccumulateTorque(i, torque, local)` each step. An index that was not returned
  crashes the process.
- `SetGravityX()`, `SetGravityY()`, `SetGravityZ()` take no arguments.
- `AddDirectionalLight(color, elevation, azimuth)` takes the direction the light comes
  from, in radians.
- A soft light is `AddRectangleLight` or `AddDiskLight`; an FEA mesh is `fea.ChMesh()`.
- `ChTriangleMeshConnected.GetIndicesVertexes()` keeps that spelling.

## Behaviour

- With rolling or spinning friction on a material, `ReportAllContacts` reports zero
  contacts on alternate steps, while `GetNumContacts()` stays correct.
- With `sens.Integrator_PATH` several lights do not add up; light a path-traced scene
  with one light or an environment map. Ambient light is added only without global
  illumination.
- `ChVisualShapeFEA` is not in the Python bindings, and the sensor never drew it.
- A standalone `fsi.ChFsiProblemCartesian` needs both `SetStepSizeCFD(dt)` and
  `SetStepsizeMBD(dt)`; without the second the fluid never advances.
- `veh.CRMTerrain.Advance()` steps the fluid but not the multibody system: also call
  `vehicle.Advance(step)` and `system.DoStepDynamics(step)`
  (`skills/feature/vehicle/terrain/reference/crm.md`).
- `fsi.SPHParameters` has `free_surface_threshold`, not `kernel_threshold`.
- Deformable and band-track tires and the vehicle JSON sub-readers are not in `veh`.
- `solver.GetTypeAsString()` cannot be called on an instance, and `scene.GetLights()`
  has no `len()`.

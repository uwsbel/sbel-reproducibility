# asset_discovery — reference: asset sources, paths, loaders

Part of the asset_discovery skill — read when you need the concrete asset-source
catalog, the project/Chrono path conventions, or the inline mesh-loading API.

## Asset Sources

### Project-local assets (`data/`)

Custom assets stored in the repository:
- `data/scene/<asset_name>/<asset_name>.obj` (scene furniture and props)

### Chrono built-in assets

Assets bundled with the PyChrono installation (accessed via
`chrono.GetChronoDataFile()`):
- `sensor/offroad/`: outdoor props (trees, bushes, rocks, cottage)
- `models/`: generic models (teapot, bunny, forklift, chess table, traffic cone, etc.)
- `sensor/geometries/`: basic shapes (box, sphere, cylinder, suzanne)
- `sensor/cones/`: cone markers
- `vehicle/`: vehicle chassis, tires, wheels (for reference scenes)

## Filename Convention

Asset filenames in `plan.assets[].filename` use source-appropriate relative
paths:

- Project assets: project-relative path under `data/scene/...`
- Chrono built-in assets: chrono-data-relative path under the Chrono data directory

The chrono-relative format matches `chrono.GetChronoDataFile()` convention.
At code-generation time, project-local paths are resolved relative to the repo
`data/` directory and Chrono built-in paths via `chrono.GetChronoDataFile(rel)`;
the generated `simulation.py` loads each mesh inline with the standard PyChrono
API (`chrono.ChTriangleMeshConnected.CreateFromWavefrontFile(path)` /
`chrono.ChVisualShapeModelFile().SetFilename(path)`), never a project helper.

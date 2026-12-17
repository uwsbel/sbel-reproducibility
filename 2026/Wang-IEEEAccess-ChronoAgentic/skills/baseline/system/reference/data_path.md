Part of the system skill — read when you need to decide whether to call `SetChronoDataPath` (bundled vs custom assets) or are debugging a missing-shader / font / texture renderer segfault.

## Data path: `SetChronoDataPath` is for CUSTOM / third-party assets, NOT Chrono's own

Default behavior: `import pychrono.core as chrono` sets `GetChronoDataPath()`
to the installed Chrono data root. That default already covers every bundled
asset (skybox, fonts, the logo, catalog vehicle/robot meshes & JSON, sample
terrain/FEA), which you load with `chrono.GetChronoDataFile(rel)`.

Decide by where the asset comes from:

- Chrono's own / bundled assets (catalog vehicles, robots, skybox, default
  textures, sample terrain): the import-time default is correct, so do NOT call
  `chrono.SetChronoDataPath()`. Resolve them with
  `chrono.GetChronoDataFile("vehicle/...")` etc.
- Custom / third-party assets (your own / external `.obj`, `.png`, heightmap,
  anything OUTSIDE the Chrono data tree): pass the file's own absolute/relative path
  straight to `ChVisualShapeModelFile().SetFilename(...)` /
  `ChTriangleMeshConnected().LoadWavefrontMesh(...)`, or, if you organize the
  custom assets under a root, point `SetChronoDataPath` at that custom root (keep the
  trailing `/`; be aware it then shadows the bundled skybox/fonts).
- Vehicle scenes: `veh.SetVehicleDataPath(chrono.GetChronoDataPath() + "vehicle/")`
  just anchors the vehicle subtree inside the install, fine to call before
  building a catalog vehicle; it does not repoint the main data path. (The
  9.0-era short forms `veh.SetDataPath` / `veh.GetDataFile` do NOT exist on
  10.0 — AttributeError; resolve files with `veh.GetVehicleDataFile(rel)`.)

### Hard rules (these prevent real segfaults)

1. Never hand-compute the path from `__file__`. The generated script lives
   under `history/iteration_NNN/`, not the chrono data root; a `__file__`-derived
   path points at the wrong place and causes renderer segfaults from missing
   shaders.

2. Do not hard-code Chrono-install absolute paths like `/home/...`, `/opt/...`,
   `/usr/local/.../share/chrono/data`. The bundled root must come from
   `GetChronoDataPath()` so scripts stay environment-independent. (A custom asset's
   own path, by contrast, is necessarily explicit, and that's fine.)

3. NEVER strip the trailing `/data/` (or `/`) when you do set a root. PyChrono
   resolves sub-resources (`irrlicht/...`, `skybox/...`, fonts/textures) by raw
   string concatenation; omitting the final separator produces the font/texture
   segfault.

### Pattern for custom / third-party assets

```python
import pychrono.core as chrono

# preferred: load an external mesh by its own path; leave the Chrono data path at default
shape = chrono.ChVisualShapeModelFile()
shape.SetFilename("/abs/path/to/custom/robot.obj")     # the custom asset's real location

# only if you keep custom assets under a root and use GetChronoDataFile-style resolution:
# chrono.SetChronoDataPath("/abs/custom_assets/")       # trailing '/' required; shadows bundled assets
```

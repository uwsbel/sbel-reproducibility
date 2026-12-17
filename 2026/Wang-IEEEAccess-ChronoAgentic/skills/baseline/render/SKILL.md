---
name: render
description: >
  How a scene is lit, surfaced, filmed and given meshes with the headless sensor
  camera. Lists what the renderer can do; the choice is made per scene.
metadata:
  compatibility: "pychrono 10.0"
  domain: vis
  tier: baseline
  set: skills
---

# Skill: render (how the scene looks)

For water in the Blender final render, see [water surfaces and optical interfaces](../../feature/fsi/reference/blender_water.md). Its optics section also applies to fixed water geometry.

For Blender final frames, use [video quality techniques](reference/video_quality.md) to map solved motion to visible surfaces, frame the event, and check lighting and optics.

The Chrono sensor settings below belong in `look.py`, and they are the whole picture. For a Blender final render nothing else is written: the bodies with their shapes and materials, the lights, the ambient light and the background of `look.py`, and each recorded liquid are carried over. Lights are matched on surfaces lit squarely; a surface lit at a slant is somewhat brighter in Blender. Judge the lighting on the `./check` preview, which Blender draws.

## Light

All on `manager.scene`. Colours are `ChColor`, positions `ChVector3f`.

| Call | What it gives |
|---|---|
| `AddPointLight(pos, color, range)` | A lamp. Crisp shadows; one shadow per object per light, so one key light reads cleanest. |
| `AddDirectionalLight(color, elevation, azimuth)` (radians) | The sun: parallel shadows over any distance. Outdoor scenes. |
| `AddSpotLight(pos, color, range, direction, falloff_start, angle_range)` | A pool of light; everything outside it is lit by ambient only. |
| `AddRectangleLight(pos, color, range, length_vec, width_vec)`, `AddDiskLight(pos, color, range, direction, radius)` | Soft and dim, almost no shadow. Fill, not a key light. |
| `SetAmbientLight(ChVector3f)` | Fill without shadows. Above about 0.4 the scene goes flat. |
| `AddEnvironmentLight(hdr_path, scale)` | Light from an environment map. Grainy unless the camera denoises. Casts almost no shadow, so pair it with a sun. |

Background, set with `b = sens.Background()` then `manager.scene.SetBackground(b)`:

- `b.mode = sens.BackgroundMode_ENVIRONMENT_MAP; b.env_tex = path`: real surroundings.
  In `chrono.GetChronoDataPath() + 'sensor/textures/'`: `sky_2_4k.hdr` (trees, blue
  sky), `driving_school_4k.hdr` (trees and houses, clouds), `sunflowers_4k.hdr`
  (fields, country road, clouds), `quarry_01_4k.hdr` (open flat ground, hazy sun),
  `kloppenheim_06_4k.hdr` (open plain, low sun), `starmap_2020_4k.hdr` (night sky,
  space), `envmap_sun_at_270_045.hdr` (black, one sun).
- `BackgroundMode_GRADIENT` with `b.color_zenith`, `b.color_horizon` (`ChVector3f`), or
  `BackgroundMode_SOLID_COLOR` with `b.color_zenith`: a plain sky, or a dark room.

An environment map is a photograph all around the scene, below the horizon too:
wherever your ground ends, the photograph's own ground shows. Make the ground reach
the horizon (a few hundred metres, with a tiled texture) so the map supplies only the
sky and the skyline. Without a map the same holds: a ground whose edge is in frame
looks like a platform in mid-air. An indoor scene needs walls or a dark background, or
the sky shows behind it.

## Surfaces

```python
look = chrono.ChVisualMaterial()
look.SetKdTexture(data + 'sensor/textures/floor.png')   # overrides SetDiffuseColor
look.SetTextureScale(6, 6)            # repeats across the shape
look.SetNormalMapTexture(data + 'sensor/textures/brick_normal.png')   # relief
look.SetRoughness(0.4)                # 0.05 mirror-like .. 1 matte; never 0
look.SetMetallic(1.0)                 # 1 for bare metal, else 0
look.SetOpacity(0.4)                  # see-through
rec.paint(system.SearchBody('table'), look)     # every visual shape of that body
```

- Roughness: rubber, asphalt, concrete 0.8-0.9; wood 0.4-0.6; paint, plastic 0.3-0.5;
  bare metal 0.15-0.4 with metallic 1. Metal looks white unless it has something to
  reflect: an environment map, or a camera with the path integrator.
- Textures under `chrono.GetChronoDataPath()`, each one tile of a surface unless noted:
  `sensor/textures/`: `floor.png` (small pale tiles), `wall.jpg` (large stone blocks),
  `brick.png` (red brick, with `brick_normal.png`), `ceiling_tile.jpg`, `door.jpg` (one
  whole door), `green_grass.jpg` (lawn), `grass_texture.jpg` (dry sand-coloured
  ground), `mud.png` (brown earth), `snow.jpg`, `rock.png` (cracked grey rock).
  `textures/`: `concrete.jpg` (smooth grey), `rock.jpg` (pale flagstones), `metal.jpg`
  (brushed grey), and two-colour quarters such as `redwhite.png` and `bluewhite.png`:
  test patterns that make a plain ball's spin visible, not real surfaces. `vehicle/terrain/textures/`:
  `dirt.jpg` (dark gravel, the closest to asphalt), `grass.jpg` (patchy grass and
  earth), `tile4.jpg` (large worn paving slabs). Not surfaces: `textures/road.jpg` is
  one whole road with green verges, and the `cubetexture_*` files are unwrapped cubes.
- A `ChVisualShapeBox` with no material or colour can render invisible.
- `SetOpacity` gives straight-through transparency with the camera's default
  `Integrator_LEGACY`. `Integrator_PATH` renders the same material opaque. This is
  transparency without refraction: submerged geometry stays geometrically straight.
  A closed mesh avoids the many overlapping interfaces of stacked transparent
  primitives; each extra interface attenuates the view and consumes ray depth.

## Cameras

```python
pose = rec.view(low, high, direction, fov=1.0, size=(1280, 720), fill=0.8)   # frames the box
frames = rec.camera(manager, parent_body, 'main', pose, fps=camera_fps, size=(1280, 720), fov=1.0)
```

- `rec.view` frames a world box seen from `direction` (box toward camera); give it
  the box the action sweeps, not only where it starts. `rec.look_at(eye, target)` is
  the pose for a hand-picked position.
- `rec.camera` supersamples 2x and denoises unless told otherwise (`samples=`,
  `denoise=`). For global illumination or the path integrator, which give real
  reflections and softer shading, build the sensor yourself:
  `sens.ChCameraSensor(body, fps, pose, w, h, fov, 2, sens.CameraLensModelType_PINHOLE,
  use_gi, denoise, sens.Integrator_PATH)`, then `SetName`, `SetLag(0)`,
  `SetCollectionWindow(0)`, `ChFilterRGBA8Access`, `ChFilterSave(rec.frame_dir(name, fps=fps) + '/')`.
  With the path integrator several lights do not add up: use one light or a map.
- Shots. One camera, framed on the path the subject takes rather than on the whole
  setting, so the subject is as large as the event allows. Build the setting only as
  large as the event needs (a lane or a channel no longer than the motion), so the
  subject is not lost in it. Look across the motion, level with it: a fall or a rise
  seen from above is flattened. When the path is many times longer than the subject,
  carry the camera with it; a camera that travels hides its travel unless ground
  markings or scenery pass behind it. Frame the part whose change is the event (a rod
  that snaps, a liquid that flows) even when the checks measure only the bodies around it. With several cameras the first in `spec.json` is the main picture of the
  delivered video and the others are inset, which makes each of them harder to read.
- A camera that travels: `carrier = rec.rig(system)`, mount the camera on `carrier`
  with a fixed pose (the pose is in the carrier's frame), and in the loop
  `carrier.SetPos(subject.GetPos())`, plus `SetRot` if it should turn. Rendered and
  checked: the subject stays centred. Do not change a sensor's offset pose in the
  loop; the render replays body poses only and would not see it.
- Capture rate is the video frame rate, never `1 / time_step`. Never add
  `ChFilterVisualize*`.

## Meshes

Prefer a model that ships with Chrono, then a generated mesh. Objects composed from
primitives look crude, so compose only simple shapes.

```sh
./asset find tire                                     # Chrono's own models, with extents
./asset tire 0.6 vehicle/hmmwv/hmmwv_tire_left.obj bench 0.9 "a wooden park bench"
```

Arguments come in threes: name, height in metres, then a path from `find` or a
description to generate from. Each mesh is written to `assets/NAME/NAME.obj` at that
size and its extents are printed. A generated mesh is Z up with its longer side along
X and its origin at the centre of its base, and takes about two minutes when new; a
Chrono model keeps its own origin and orientation. A mesh is one rigid piece: a part
that must move on its own (a wheel, a blade, a door) is its own mesh on its own body,
and the rest is described without it ("a skateboard deck with trucks, no wheels").

```python
shape = chrono.ChVisualShapeModelFile()
shape.SetFilename('assets/tire/tire.obj')    # never SetScale: the renderer ignores it
body.AddVisualShape(shape)                   # or (shape, chrono.ChFramed(offset)) to move it
```

- Collision is separate: primitives sized from the printed extents, or a convex
  decomposition for a hollow or concave object (`feature/assets/reference/mesh_collision.md`).
  List the file as the entity's `mesh` in `spec.json`; `./check` compares the mesh with
  the declared size.
- A vehicle is best built with `pychrono.vehicle` (see the vehicle skill), which loads
  Chrono's chassis, wheel and tire meshes itself.
- A liquid or a deformable body is drawn from the solver's own geometry
  (`rec.fluid`, FEA visualisation), never from a mesh file.
- A triangle mesh with `SetMutable(True)` shows updated vertex positions and normals
  on successive sensor updates, with fixed vertex counts and face connectivity.
  Update both arrays, keep normals finite, and keep the same sensor manager.
  This does not add mesh state to deferred capture: `poses.npz` contains only rigid
  poses, so a deforming surface also needs its own solved-geometry cache and replay.

## Native sensor limits

The stock Python sensor path supports straight-through transparency in LEGACY.
Use a refractive renderer when the image depends on bending light. The sensor has
no built-in foam, spray, crest, smoke, fire or motion-blur effect. Resolved liquid
geometry can still be displayed from solver snapshots.

The stock Python bindings lack the light descriptor needed to modify point and
spot lights in place. Moving shadows can come from solved occluders under a fixed
source. For a moving source in a Blender replay, transform both the emitter and
its optical axis from the recorded body pose at each frame.

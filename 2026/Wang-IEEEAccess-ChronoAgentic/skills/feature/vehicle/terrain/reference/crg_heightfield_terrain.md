Part of the vehicle/terrain skill — read when building a **sampled-road demo** (a CRG `.crg`
racetrack/road, or any road-mesh + surrounding-terrain pair). It is the load-bearing recipe for
"tarmac ribbon on grass" scenes and supersedes the older swept-apron approach on compact tracks.

# CRG / sampled-road terrain — road ribbon + heightfield grass

## The four rules (each learned from a shipped bug)

1. **ONE collision surface under the tire.** The road is the *only* `RigidTerrain.AddPatch` mesh
   patch. The surrounding grass is a **visual-only `chrono.ChBody()`** (fixed,
   `ChVisualShapeTriangleMesh`, **no** `ChCollisionModel`) — NEVER a second `AddPatch`. Two rigid
   collision sheets within a tire radius (~0.3 m) of each other **pinch the tire and lock the car**
   (~0.6 m/s, steering at full lock) even though *either sheet alone* drives at full speed.
   `GetNumContacts()==0` is normal — TMEASY queries the terrain **height field**, not a Bullet
   contact, so the pinch is the height/normal query flickering between the two sheets.

2. **The grass is a single-valued HEIGHTFIELD `z = f(x,y)`, NOT a swept apron.** A wide (±40–60 m)
   apron swept along the road is a *multi-valued* surface on a compact self-folding circuit: every
   section throws a 100 m-wide grass blanket, so folded-back sections' aprons pile up across the
   infield at different elevations. As geometry that is fine; as a *rendered* surface it is a
   disaster — see "Why the swept apron fails" below. A heightfield indexed by (x,y) **cannot
   self-overlap by construction.** Build it with `crg_demo/make_terrain_heightfield.py` and feed the
   SAME mesh to the visual grass AND to `ground_z` (rule 3).

3. **Foot props on the SAME heightfield the camera sees.** `scene_layout.ground_z_fn` must read the
   *visible* ground mesh, not a different (multi-valued) apron. If props foot on one surface and the
   camera renders another, trees float or the ground clips through their trunks ("ground overlaps
   tree"). One mesh → `terrain_meshes` (visual) and `ground_z_fn` (footing).

4. **Paint road markings ONTO the road surface, not at the centreline z.** Edge/lane lines placed at the
   *centreline* z with a *yaw-only* box float above the low shoulder / sink into the high one (camber) and
   do not lie flat on a grade — on an 11 % grade a horizontal segment floats its ends ~cm above the tarmac
   (45.8 % of edge points off >5 cm on `wtd41_road_course`). Sample the **road-mesh z at each edge point**
   and orient each short segment to the **local road-surface normal**. Full recipe: "Lane / edge-line
   markings must follow the ROAD SURFACE" below.

## Why the swept apron fails (so you recognise it in a render)

On a compact circuit the multi-valued apron renders as, in order of how much it screams "broken":
- **Floating grass slabs / tan mounds** — a raised sheet from one section hangs over another,
  casting a shadow gap and hiding what's under it.
- **Large-area z-fighting** — two near-coplanar sheets → mottled moiré / diagonal dark bands.
- **Ground clipping tree trunks** — props footed on the multi-valued `ground_z` (nearest-vertex)
  land on the wrong sheet.

A lower-envelope / z-buffer mesh trim (`crg_demo/trim_apron_selfoverlap.py`, keep the lowest sheet
per xy) only **reduces** the stacking — the survivor is still a cliff-and-mound patchwork and
`ground_z` is still multi-valued. **Don't iterate on trimming; switch to the heightfield.** The
heightfield is the right choice for BOTH compact circuits (fill the bbox) and spread-out tracks
(`band`-mask it — see the generator section) — there is no track shape where the swept apron wins.

## The heightfield generator (`crg_demo/make_terrain_heightfield.py`)

`make_terrain_heightfield.py <road.obj> <out_terrain.obj> [res=2.5] [margin=60] [sink=0.08] [sigma_m=4] [band=0]`

Algorithm — a single-valued grid, so no xy can carry two elevations:
1. Load the ROAD vertices as elevation control points; build a `cKDTree` over their (x,y).
2. Grid the site bbox + `margin` at `res` m spacing.
3. Each grid cell z = **nearest road-vertex z** (the road defines terrain elevation everywhere).
4. `gaussian_filter(sigma = sigma_m/res)` to erase the Voronoi seams where the nearest section
   switches (a single-valued field stays single-valued under a blur).
5. Subtract `sink` (~0.08 m) so the road always reads on top of the grass.
6. Emit an OBJ grid mesh with **baked isotropic UVs** (`uv = x/4, y/4` → grass tiles every 4 m).

`res 2.5, margin 60` over a ~1 km circuit ≈ 95 k verts / 190 k faces, generates in <1 s.

### `band` (7th arg) — REQUIRED for a spread-out / point-to-point track

A **compact** circuit (barber) folds through a small bbox, so a full-bbox heightfield fills naturally.
A **spread-out** loop or a long point-to-point (RoadCourse's 6.2 km loop across a 293 ha site,
Nordschleife's 21 km) has a huge bbox that is *mostly* far from any road. There, nearest-road-z
invents large flat Voronoi **plateaus and cliffs** across the empty infield — geometrically single-valued
but ugly, and pointless since the low chase/onboard/aerial cameras never see it. Pass `band=<metres>`
(e.g. `75`) to keep only grid cells within that distance of the road: a single-valued grass **ribbon**
hugging the tarmac (with vertex compaction so the OBJ stays lean — a 6.2 km band is ~150 k verts, not the
540 k full-bbox grid). Rule of thumb: **compact circuit → band 0 (fill bbox); spread-out/long → band ≈ 60–80 m.**
(This supersedes the older "a swept apron is fine on a spread-out track" advice — the band-masked
heightfield gives the same near-road coverage AND is guaranteed single-valued.)

## Wiring into `simulation.py`

```python
TERRAIN_OBJ = os.path.join(CRG_ASSET, "barber_lap_terrain.obj")   # from make_terrain_heightfield.py

# rule 1: road is the ONLY collision patch
terrain = veh.RigidTerrain(system)
road = terrain.AddPatch(nsc(0.95), chrono.ChCoordsysd(...), ROAD_OBJ, True, 0.01, True)
road.SetTexture(veh.GetVehicleDataFile("terrain/textures/concrete.jpg"), 3, 200)
terrain.Initialize()

# rule 2: grass = visual-only heightfield body
grass = chrono.ChBody(); grass.SetFixed(True); grass.SetName("grass_terrain")
gm = chrono.ChTriangleMeshConnected(); gm.LoadWavefrontMesh(TERRAIN_OBJ, True, True)
gv = chrono.ChVisualShapeTriangleMesh(); gv.SetMesh(gm)
gmat = chrono.ChVisualMaterial(); gmat.SetKdTexture(veh.GetVehicleDataFile("terrain/textures/grass.jpg"))
gmat.SetTextureScale(1, 1)   # heightfield bakes 4 m-tile UVs — do NOT re-scale
gv.AddMaterial(gmat); gv.SetColor(chrono.ChColor(0.26, 0.38, 0.18))
grass.AddVisualShape(gv, chrono.ChFramed()); system.Add(grass)

# rule 3: props foot on the SAME heightfield the camera sees
ground_z = L.ground_z_fn(L.load_terrain_xyz(TERRAIN_OBJ))
```

## Verification (do all three — a metric alone lied twice on `barber_full_lap`)

1. **Single-valued**: every (x,y) has exactly one z (0 duplicate xy) — trivially true for a grid, so
   this really checks you didn't accidentally feed the apron.
2. **Matches the road**: `heightfield_z − road_z ≈ −sink` at road sample points (100 % within 0.5 m).
   cKDTree the heightfield, query road verts.
3. **LOOK at the render** — pull 10–20 stills across the WHOLE lap (a chase-cam spot-check missed the
   overlap twice) and inspect the far field + **tree bases**. Smooth continuous grass, trunks meeting
   the ground, no slabs/mounds/bands.

## Lane / edge-line markings must follow the ROAD SURFACE, not the centreline

Painted lines (procedural boxes on the shoulders) look wrong on a graded/cambered CRG road if placed at
the **centreline z** with a **yaw-only** rotation: laterally they sit at the wrong height (camber makes the
edge higher/lower than the centre) and a flat box does not lie on a tilted surface — on an 11 % grade a
horizontal segment floats its ends ~cm above the tarmac (measured 45.8 % of edge points off >5 cm on
`wtd41_road_course`). Fix each segment:
1. **z from the ROAD MESH at the edge point**, not the centreline: `road_z = cKDTree(road_xy).query(edge)`
   → captures camber. Place the box at `road_z + ~0.02`.
2. **Orient to the local surface normal** (grade pitch + camber roll): sample `road_z` a little ± along
   heading and ± across for the surface tangents T (along) and B (across), `N = T×B`, then
   `m = chrono.ChMatrix33d(); m.SetFromDirectionAxes(ChVector3d(*T), ChVector3d(*B), ChVector3d(*N)); q = m.GetQuaternion()`
   and `body.SetRot(q)`. Use short segments (~2 m).

## Cross-references
- **Keep the car on the tarmac** (road-only collision means an off-road excursion falls through):
  curvature-adaptive speed on the driver — `vehicle/driver/reference/path_follower.md`.
- **Recenter** far-from-origin sampled tracks (Bullet mesh collision fails at large coords) and
  **bake mesh-prop scale** for OptiX — memories `crg-racetrack-terrain-single-surface`,
  `opencrg-no-python-binding`, `optix-ignores-setscale-bake-mesh`.

# fsi — rendering (OptiX sensor: sphere proxy, particle mesh & reconstructed surface)

Part of the `fsi` skill — read when turning an SPH sim into a review video. All facts below
were verified end-to-end on the 9.0.1 run env while building
`history/dam_breach/iteration_002` (spheres) and `iteration_003/004` (surface); OptiX sensor
render + FSI SPH are both verified on 10.0 (`pychrono10`), so the same paths carry over.

## What the OptiX sensor can and cannot draw (verified)

The sensor renders **standard `ChBody` visual shapes only** (box, sphere, cylinder,
`ChVisualShapeTriangleMesh`). It does **NOT**:
- render raw SPH markers,
- render a `ChParticleCloud` field (at most a single instance appears, never the cloud —
  effectively EMPTY; see Tier 1.5), or
- render a `ChVisualShapeFEA` (blank) — see `../../fea/reference/headless_render.md`.

So every FSI render path works by **mirroring already solved fluid state onto
non-colliding `ChBody` render proxies each frame.** These proxies are visualization,
not the water solver and not physical protagonists.

Other verified sensor behaviour you must design around:
- **Dynamic proxy `SetPos()` IS reflected** every frame. Mark each in-loop call
  `# lint-ok: review proxy from solved state`; the receiver name must identify it as a
  proxy/marker/visual body, and it must never feed physics or telemetry.
- **Immutable mesh geometry and material color are cached at scene build.** A fixed-topology
  `ChVisualShapeTriangleMesh` with `SetMutable(True)` can update its vertex/normal arrays
  on the current 10.0 OptiX build; it cannot change vertex or triangle counts. This is
  useful for a single-valued height field derived from solved particles, but not a
  general solution for splashsurf meshes whose topology changes every frame. Recolouring
  or swapping a mesh on a live manager remains unsupported by this route.
- **Rebuilding `ChSensorManager` in-process CRASHES** (`cudaErrorIllegalAddress`). To render
  geometry that changes topology every frame (a reconstructed surface), render **one frame
  per OS subprocess** (clean OptiX context each); a self-re-invoking `simulation.py --frame N`
  is the pattern (`iteration_003/004`).
- **`ChFilterSave` mangles ABSOLUTE paths** (strips the leading `/`, mirrors the tree under
  cwd, then fails). Pass a RELATIVE dir and `os.chdir` to the output root first.
- **Transparency is integrator-dependent, and is not refraction.** `Integrator_LEGACY`
  honours opacity and can show objects through a closed water mesh; `Integrator_PATH`
  renders that same material opaque on this build. Neither route here establishes
  physical refraction/IOR or caustics. Do not infer transparency from a material's
  opacity value without checking the actual camera output.

## Tier 1 — sphere proxy (fast, robust)  → `iteration_002`

One reused, fixed, collision-free sphere `ChBody` per fluid marker; `SetPos` it from the
markers each render frame. Color **statically** by initial position ("dye bands", because
per-frame recolor is ignored) — it reads the folding/mixing well. ~25k spheres render fine.
Granular: sand-colored; water: blue. Add semi-transparent tank walls with
`ChVisualMaterial.SetOpacity(<1)` for context. One persistent manager (no per-frame rebuild),
since the body *set* is fixed and only poses change.

```python
marker_proxy.SetPos(marker_position)  # lint-ok: review proxy from solved state
```

The SPH arrays remain the authoritative water state. Proxy coordinates never become
inputs to the FSI/MBD step.

## Tier 1.5 — merged icosahedron particle mesh (discrete particles at scale)

Canonical helper: `scripts/media/render_sensor_sph.py`. Use when the ask is literally "show the
SPH particles", or when the marker count outgrows Tier 1 — one `ChBody` sphere per marker
does not scale to 50k+ markers. Do NOT reach for `chrono.ChParticleCloud`: in this build it
renders EMPTY through the OptiX sensor even with a sphere visual shape attached.

Instance a unit icosahedron (12 v / 20 f) at every marker via numpy broadcasting, merge into
ONE trimesh, attach as a single `ChVisualShapeTriangleMesh` on a fixed `ChBody`:

```python
V = (IV[None] * r + P[:, None, :]).reshape(-1, 3)     # IV (12,3) unit icosahedron, P (n,3)
F = (IF[None] + (np.arange(len(P)) * 12)[:, None, None]).reshape(-1, 3) + 1
np.savetxt(fh, V, fmt="v %.3f %.3f %.3f")             # fast OBJ write
np.savetxt(fh, F, fmt="f %d %d %d")
# load as ChTriangleMeshConnected.LoadWavefrontMesh -> ChVisualShapeTriangleMesh, fixed ChBody
```

**Sub-millimetre merged particles require explicit unit normals.** Correct outward winding is
not sufficient at this scale: for a radius-0.0006 m icosahedron, the squared face cross product
is about `1.19e-13`, below the OptiX geometric-normal fallback threshold observed here, so a
correctly wound mesh can still render as featureless black water. Emit one outward unit `vn` per
face, write each face as `f v1//vn v2//vn v3//vn`, and load with
`LoadWavefrontMesh(obj, True, False)` on PyChrono 10. Keep two assertions in the exporter: every
normal has positive dot product with its face centroid (outward), and the loaded mesh has the
expected normal-map/count. Do not increase particle radius or alter the physics to hide this
rendering defect.

~54k markers → ~1.08M tris, fine for OptiX (~2–3 s/frame including import + render). Radius
≈ 0.6 × SPH spacing reads as a continuous granular water body — the discreteness is the
point (bow wave / wheel churn visible marker-by-marker). Every frame is a fresh marker field,
so render subprocess-per-frame (same crash note as above). **With `use_gi=True` you MUST use
`supersample=1`**: GI + supersample ≥ 2 on the big merged mesh crashes OptiX (denoiser
"illegal memory access" in autoexposure, then `OPTIX_ERROR_INTERNAL_ERROR`).

## Tier 2 — reconstructed surface (realistic)  → `iteration_003/004`

Per frame: splat markers → density grid → smooth → marching cubes → triangle-mesh surface →
render with path-traced GI. Continuous "CGI water", much better than spheres.

```python
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage import measure
# P = fluid marker positions (N,3); fixed grid (lo,hi,dx) across all frames -> no jitter
dims = np.maximum(8, ((hi - lo) / dx).astype(int))               # dx ~ 0.01
H, _ = np.histogramdd(P, bins=dims, range=list(zip(lo, hi)))     # splat
field = gaussian_filter(H.astype(np.float32), sigma=1.7)         # smooth
field /= max(float(np.percentile(field[field > 0], 92)), 1e-6)  # normalize -> stable level
verts, faces, normals, _ = measure.marching_cubes(field, level=0.45, spacing=(dx, dx, dx))
verts += lo                                                      # voxel -> world
# write OBJ (v / vn / f), load as ChTriangleMeshConnected.LoadWavefrontMesh(obj, True, True),
# attach to a fixed ChBody via ChVisualShapeTriangleMesh, render in its own subprocess.
```
Because the mesh topology changes each frame and geometry is cached, **render each frame in a
separate process** (see the crash note above). 45 frames + 1.5 s sim ≈ 53 s; 120 frames +
4.0 s sim ≈ a few minutes.

Material (canonical: `scripts/media/fsi_surface_render.py`):
- **Water** — translucent blue: deep-blue diffuse, `SetMetallic(0.0)`, `SetRoughness(~0.12)`,
  white specular, Fresnel edge sheen, **`water_opacity=0.5`** (translucent is the standard
  look; do not render water opaque).
- **Granular** (sand/soil) — opaque sand: diffuse ≈ `(0.74, 0.64, 0.42)`,
  `SetRoughness(0.95)`, low specular ≈ `(0.20, 0.18, 0.15)`, `opacity=1.0`.

## Reconstruction backend — splashsurf first, histogram only as fallback

`scripts/media/fsi_surface_render.py` has two backends. **Prefer splashsurf** (`pip install pysplashsurf`,
see `../SKILL.md`): it evaluates a real SPH kernel density field, whereas the fallback bins markers
into a voxel histogram and therefore **aliases against the marker lattice**.

Measured on a KNOWN-FLAT field — an undisturbed basin at t=0, 64,736 markers on a perfect
Cartesian lattice at spacing 0.012, where the true surface is exactly flat so every wiggle is
pure artifact:

| backend | reconstructed surface ptp | time / frame |
|---|---|---|
| histogram + gaussian + marching cubes | **4.03 mm** | a few s |
| splashsurf (`reconstruction_pipeline`) | **0.03 mm** | 0.44 s |

4 mm is the same size as the 3-5 mm ripples such a scene is about, so the artifact is not cosmetic.
Same physics, same camera, backend swapped — the pipeline's Gemini VIDEO review went from
*"waves manifest as a complex, turbulent pattern rather than clear, distinct concentric rings"*
(3/4 objectives) to *"distinct concentric rings are seen propagating from the center to the walls"*
(4/4). Note the scope of that claim: a still-frame reviewer scoring 8 sampled frames Yes/No
answered Yes on BOTH backends (3 runs each) — it did not resolve the difference at all.
Sampled stills are weak evidence for a time-domain criterion like "ripples propagate outward";
trust the video review for those.

**The histogram artifact shows up as a CROSS on a still surface.** `dims = ((hi-lo)/dx).astype(int)`
truncates, so the actual bin width is not the requested `dx` (0.004 → 0.0040144), which puts
marker-pitch / bin-width at 2.9893 instead of 3. The sub-bin phase then drifts ~0.7 of a cycle across
the tank — one broad density band in x and one in y, crossing at the middle. It is worst in frame 0
(the marker lattice is perfectly regular there) and fades as the fluid disorders. Two diagnostics
that identify it in seconds: (1) dither the markers by ~0.5 mm and re-render — a moire vanishes,
real physics does not; (2) sum the smoothed field per x-slab on a still frame — it read **30% ptp**
where the true answer is 0. Do NOT "fix" it by snapping the grid to the lattice: making bin width
exactly `spacing/3` makes it WORSE (60% ptp), because every marker plane then lands at the identical
sub-bin offset and the stripe never averages out.

## Reconstruction grid must be sized against the FEATURE, not the tank

(Applies to the histogram fallback only — splashsurf takes `cube_size` in units of particle radius
and has no such grid to tune.)
`recon_dx` / `recon_sigma` are what decide whether a small surface feature survives to the
video, and the defaults erase gentle ones. Measure the feature's amplitude in the 3a
physics-only pass first (a radial crest-height table costs nothing), then size the grid:

- A small body dropped into still water measured ring amplitude at only **3-5 mm** on a 0.8 m
  basin. The default `dx=0.01, sigma=1.7` smooths over ~17 mm — the rings simply were not there.
- `dx=0.004, sigma=1.6` (≈6.4 mm) rendered them crisply: the smoothing has to be **well under
  the feature amplitude's wavelength** (80-120 mm here) but **above the SPH lattice spacing**
  (0.012), or the marker lattice itself shows up as a grid texture on the surface. `sigma=1.2`
  at the same `dx` left visible lattice stipple; 1.6 removed it without touching the rings.
- Violent features (dam-break bore, wheel churn) have 10-50x this amplitude and are fine on
  the defaults. Refine only when the physics you need to show is gentle.

**`spray=True` is for violent scenes only.** Its isolated-particle test (`neighbors < 22`
within `dx*5`) assumes a dense bulk. At `dx=0.004` / spacing 0.012 that radius holds almost
no neighbours, so it flagged **63,988 of ~65k markers** in that basin and re-drew the entire
free surface as voxel cubes — the exact look this file says never to ship. Sanity-check the
printed `spray cubes = N` against the marker count; if it is a large fraction, turn it off
or raise `spray_radius`.

## Realism knobs (sensor)

`ChCameraSensor(body, fps, offset, w, h, hfov, supersample, LENS, ...)`
→ path-traced **global illumination**. **The ctor changed shape in 10.0** and the enum moved:
`sens.PINHOLE` no longer exists (it is `sens.CameraLensModelType_PINHOLE`), and the single
9.0.x `use_gi` bool became `use_diffuse_reflect, use_denoiser, Integrator` —
10.0 is `(..., supersample, LENS, use_diffuse_reflect, use_denoiser, Integrator, gamma, use_fog)`
with `sens.Integrator_PATH` for GI. `scripts/media/fsi_surface_render.py` now branches on
`hasattr(sens, "CameraLensModelType_PINHOLE")` and carries both forms. Same story for the key
light: `scene.AddAreaLight` was renamed `AddRectangleLight` in 10.0, and the helper's old
`hasattr(...)` guard meant it silently rendered with NO area light on 10.0 instead of failing.
`scene.SetBackground(Background())` GRADIENT / ENVIRONMENT_MAP sky;
`SetFogScatteringFromDistance` depth haze. With `use_gi=True` keep **`supersample=1`** —
GI + supersample ≥ 2 crashes OptiX on large meshes (denoiser illegal-memory-access during
autoexposure); GI at supersample 1 is stable and still beats GI-off flat lighting (soft
contact shadows).

## `fsi_surface_render.py`'s camera hfov is HARDCODED — only eye/target are yours to place

`render()`'s public signature takes `eye`/`tgt` and nothing else; `render_frame` builds the
`ChCameraSensor` with a bare literal `1.05` (rad) at both 10.0/9.0.x ctor call sites — there is
no `hfov` kwarg anywhere in the call chain, so writing an `hfov:` value into a plan's camera spec
is a no-op against this renderer (verified 2026-08-06, `tuning_fork_water_ripples`). A camera
placed by eyeballing eye/target against this fixed FOV can look fine in isolation and still
mathematically fail to fit the scene: a plan committed `eye=(0,-0.39,0.77)`,
`target=(0,0,0.09)` framing a 0.54 x 0.54 x 0.11 tank shell and claimed "keeps the whole tank in
frame" — first-frame review caught the near wall cropped out across ~70% of the frame width, and
re-deriving the geometry showed the near wall's outer-base corner sat **2.93° outside** the
`atan(tan(hfov/2)/aspect)` vertical half-FOV the fixed 1.05 rad implies. **Before committing a
camera in the plan, work the check, not the eyeball**: compute `fwd = normalize(target-eye)`,
`up`/`right` from it, project every extreme corner of the visible geometry (here: the tank
shell's 4 top/bottom near/far corners) into camera space, and confirm every one sits inside
`atan(tan(hfov/2)/aspect)` with margin — hfov is fixed, so the only levers are `eye` (distance,
height) and `target` (re-aim), and a pure re-aim at a too-close eye cannot always close the gap
(confirmed on this run: best achievable margin at the original eye was still negative). Re-run
the same check after any fix — the corrected camera above was independently re-verified by the
NEXT review pass from pixel bounding-boxes in the rendered still, not just trusted from the algebra.

## Pose capture & hand-built meshes (silent killers)

- **`ChBodyAuxRef` bodies (built-in vehicle chassis): capture `GetFrameRefToAbs()`, not
  `GetPos()`.** The visual mesh is anchored at the REF frame while `GetPos()` returns the
  COM (~1.6 m behind on the Polaris) → the rendered chassis sits offset and the wheels
  detach from it. Fall back to `chrono.ChFramed(b.GetPos(), b.GetRot())` for non-AuxRef
  bodies (spindles, decks).
- **Use NAMED intermediates when reading a frame:** `fr = b.GetFrameRefToAbs();
  p = fr.GetPos()`. Chaining `.GetPos().x` on the temporary frame reads FREED memory →
  constant garbage (~-1.2e17) in every captured frame. It is undefined behaviour that can
  "work" for a while, then zero out the whole vehicle.
- **SWIG rejects `np.float32` scalars.** `ChVector3d(*arr)` / `ChQuaterniond(*arr)` accept
  `np.float64` (a `float` subclass) but TypeError on `np.float32` — if poses are stored
  float32 to halve disk, `.astype(float)` them right after `np.load`.
- **Hand-built box OBJs must wind faces CCW-outward.** With no vertex normals, OptiX derives
  the normal from triangle winding and renders inward-wound faces as unlit BLACK backfaces
  (Blender hides the bug — it renders double-sided). Whenever you emit a normal-less OBJ,
  verify the winding or the face toward the camera goes pure black.

## Assembling the video (ffmpeg gotcha)

The `image2` demuxer STOPS at the first gap in an `img_%06d.png` sequence — one failed frame
(a transient OptiX hiccup) silently truncates the video. Before assembling: list the indices
on disk, detect missing ones, re-render them, then run ffmpeg.

For large merged meshes, parallelize CPU OBJ construction but serialize the complete OptiX
manager lifetime with one inter-process `flock`: acquire before manager construction and release
only after `manager.Update()` has completed and the manager has been destroyed. Each worker writes
an atomic per-frame audit sidecar; the parent validates and merges sidecars only after all workers
finish. Never let workers append to one shared manifest.

Two protocol traps are mechanically subtle:

- Import the clock module with a stable alias such as `import time as wallclock`. A module-level
  physics loop like `for time, angle in ...` rebinds a bare `import time`, and the later scheduler
  then fails at `time.monotonic()` before producing a frame.
- A `lock_released_ns` sampled *after* `LOCK_UN` is merely a post-release observation. Another
  process may legitimately acquire the lock before that timestamp, so comparing it with the next
  `lock_acquired_ns` creates false overlap failures. Prove serialization using manager lifetimes
  (`previous.manager_destroyed_ns <= next.lock_acquired_ns`), or sample a
  `lock_release_started_ns` immediately before unlock. Retain the manager-lifetime non-overlap
  check as the primary GPU-safety invariant.

## Tier 0 — matplotlib 3D scatter (legacy fallback)

Extract marker positions per frame → `Axes3D.scatter` colored by speed → ffmpeg. Works with
no GPU/sensor but looks like a point cloud; use only if the sensor path is unavailable.

Canonical helpers: `scripts/media/fsi_surface_render.py`, `scripts/media/render_sensor_sph.py`.

## Making an SPH scene READ on video

Four rules about how an SPH scene should be *shown*, each earned over several repair passes.
The general legibility rules (perception floor, framing, shutter) are in
`baseline/render/reference/legibility.md`; these are the SPH-specific ones.

- **Capture fast, assemble slow.** Flow at 0.5 m/s moves ~17 mm per frame at 30 fps, which is
  read as "particles jump between positions... jerky". Sample frames at 60 Hz in the sim loop
  (`frame_dt = 1/60`) and pass `render_fps=30` to `fsi_surface_render.render` — the ffmpeg
  assembly rate is the playback rate, so this is half-speed video with no physics change. This
  alone fixes most "smooth and continuous" failures.
- **`fsi_surface_render` has THREE overlay layers** (`solid_*`, `solid2_*`, `solid3_*`), each
  with its own kind/colour/opacity. Use them for graded, per-frame-recomputed subsets of the
  markers — keying an overlay on marker AGE draws a crust that grows back from the front (the
  leading material is the oldest), and seeding one from the outermost markers, clamped to a
  plane, draws a spreading halo that never floats.
- **A `shell_mesh` overlay renders OPAQUE — its committed `opacity` does not reach the pixels.** A dispenser committed at `opacity 0.20` transmitted *zero* background: probing
  `cam/*.mp4` across a horizon step, pixels inside the box silhouette were a constant
  `(156,173,204)` through rows where the step was plainly visible on both sides. The cost is not
  cosmetic — a vessel drawn opaque hides whatever is inside it (here the residual charge) and
  occludes everything behind it, which killed the one camera whose stated reason to exist was the
  top-of-stack view. **Plan around it: never let an enclosing `shell_mesh` overlay sit on the
  sight-line of a scored subject**, and do not budget a camera whose only value is a view through
  such a shell. Verify with a pixel probe across a known background discontinuity rather than by
  eye — a translucent-looking pale box on a pale ground is indistinguishable from an opaque one
  in a glance, which is why this survived a first-frame arrangement review that passed on every
  other criterion.

- **Know the representation's ceiling.** "Merge into a continuous mass", "blend at the edges",
  "gentle dissipating ripples" resisted every sphere/mesh-composite treatment tried: a marker
  composite can change colour and coverage but never *coalesce*, and mesh + overlay still reads
  as a pile of particles. Budget for a negative review on such wording, or plan a genuinely
  different substrate.
- **Tank size sets the aftermath.** In a 1.0 × 0.6 m pan an entry wave reflects in 0.3 s and
  superposes into a seiche that "surfs" a floating body — correct for a bucket, wrong for a
  pool. Doubling the free surface area plus artificial viscosity 0.03 → 0.06 lets the ripple
  train decay geometrically instead of ringing between the walls.

## Why `WriteReconstructedSurface` is a no-op — use the `pysplashsurf` bindings

`fp.WriteReconstructedSurface(dir, name)` does nothing on either build here and **cannot be
fixed by installing a binary**: `CHRONO_HAS_SPLASHSURF` is a compile-time macro.
`cmake/FindSplashsurf.cmake` does `find_program(splashsurf)` at CONFIGURE time and bakes the
absolute path into `#define SPLASHSURF_EXECUTABLE`; with nothing found,
`src/chrono_fsi/sph/CMakeLists.txt` emits `#undef CHRONO_HAS_SPLASHSURF` and both call sites
(`ChFsiProblemSPH.cpp:627`, `ChFsiSplashsurfSPH.cpp:37`) `return`/`throw` behind `#ifndef`.
Verified 2026-07-28: the generated `chrono_fsi/sph/ChFsiConfigSPH.h` reads
`#undef CHRONO_HAS_SPLASHSURF` in BOTH the conda `pychrono10` package and the local source
build. splashsurf is **not vendored** either — Chrono ships only the finder plus a `system()`
wrapper class; upstream publishes **no prebuilt binaries**.

**Do not rebuild Chrono for this.** The reconstruction is a pure post-process on marker
positions, and the official Python bindings do the whole job in-process:

```
"$CHRONO_PY" -m pip install pysplashsurf     # 3 MB abi3 wheel, no Rust toolchain, no PATH change
```

`pysplashsurf.reconstruction_pipeline(P, particle_radius=spacing/2, rest_density=1000.0,
smoothing_length=2.0, cube_size=0.3, iso_surface_threshold=0.6, subdomain_grid=True,
multi_threading=True)` returns a mesh with `.vertices` / `.triangles` /
`.vertex_normals_parallel()` — no JSON file, no subprocess, no OBJ round-trip. The radius
convention is Chrono's own (`m_splashsurf->SetParticleRadius(m_spacing / 2)`,
`ChFsiProblemSPH.cpp:313`); the 2.0/0.3/0.6 triple is what `demo_FSI_ObjectDrop.py` uses.
`scripts/media/fsi_surface_render.py` already prefers this backend and falls back to the skimage path
on `ImportError`. The measured quality difference is in "Reconstruction backend" above.

## Offline cached-snapshot controller profile (one solve, then barrier, then replay)

An offline renderer must not solve once for physics, solve again for a still, and solve
again for video. Cache the scored FSI/MBD state during ONE solve, then render from those
immutable snapshots in the same authoritative parent worker:

1. Put this exact tagged marker in the review-only renderer block:
   `# pipeline-profile: cached-snapshot-render-v1  # review-only`.
2. Complete the physics solve once and retain every render snapshot plus the final CSV.
3. Render snapshot zero into each real frame directory, but do not assemble or delete it.
4. Call `rec.first_frame_done("cam/<frames>", ...)`. Under `pipeline_ctl.py` this writes
   the normal first-frame evidence and pauses the parent PID. Approval returns `False`.
5. Render snapshots 1..N without stepping FSI/MBD again, assemble `cam/*.mp4`, and clean
   the *rendered-PNG scratch* directories. The controller hashes the parent process,
   source/helper, first-frame report, CSV, and video before ACCEPT.

**NEVER delete the snapshot cache itself.** The directory holding the retained
`P_*.npy` / `S*_*.npy` state is a declared `physics_cache_paths` root, and
`pipeline_ctl.py` re-verifies **every file in it by SHA at ACCEPT**, not just at
`physics_ready` (`validate_physics_marker` → `physics cache artifact changed or is
missing: <path>`). A tidy-up `shutil.rmtree(frame_snapshot_dir)` at the end of the
render-only region therefore fails ACCEPT *after* the full solve and replay have
already been paid for — in a floating log example that was ~90 min of GPU one `rmtree` away from
being unacceptable, recoverable only because the controller had published its own
hash-bound copy under `.runtime/<run>/_physics_cache/<physics_core_hash>/files/`.
Half a gigabyte of `.npy` is the cheap half of that trade; the run tree is gitignored.
Clean `cam/_work` and the per-frame PNG scratch dirs freely — they are not cache roots.

Review-only skeleton (the concrete renderer may use subprocesses, but only on cached state):

```python
# >>> review-only >>>
# pipeline-profile: cached-snapshot-render-v1
render_snapshot(snapshots[0], "cam/fluid_frames/frame_000000.png")
if rec.first_frame_done("cam/fluid_frames"):
    pass                              # explicit CHRONO_FIRST_FRAME reproduction only
else:
    for i, snapshot in enumerate(snapshots[1:], 1):
        render_snapshot(snapshot, f"cam/fluid_frames/frame_{i:06d}.png")
    # no assemble/cleanup call: the controller turns cam/fluid_frames into
    # cam/sensor_fluid_frames.mp4 at CAPTURE_HZ and removes the PNGs after exit
# <<< review-only <<<
```

The profile marker without the barrier call, and an offline renderer without the profile
marker, both fail controller preflight. Never extract a still from an
already assembled mp4: that puts the review after the expensive replay and provides no
early-stop boundary.

## An occluder is judged at its INNER EDGE, never at its centre

A drawn wall/bank/rail between the camera and the subject blocks the sightline with the
*near top edge* of its solid, not with its centroid. In a floating log example the script's own
sightline check evaluated the near bank at its centre (y = -1.85, ray at 0.715 -> "clears")
while the occluding inner edge (y = -0.75) put the ray at 0.474 and would have hidden
35-68% of the floating log for the whole replay. It survived arrangement review because
the first frame is taken at the spawn pose, where the subject still rides above the
obstruction -- the defect only appears hundreds of frames later, after the expensive
replay is paid for. Two consequences:

- Evaluate every occluder-vs-sightline check at the solid's inner edge, at several
  cross-stream stations, and against the subject's LOWEST scored pose, not its first one.
- Where a solid must be tall for collision but short for the camera, split the two:
  draw the visual to a clipped height and keep the collision box at full size, then
  assert the drawn/solid split mechanically and print the resulting sightline floors.
  Disclose the split as an honest limitation -- the near side reads as cut away.

## Check camera framing by PROJECTION before you pay for the render passes

`hfov` is hard-coded in the backend (see above), so framing is solved only through eye/target —
and a plan's committed camera literals can be simply wrong. Project the scene's extreme corners
(structure bases, the downstream end of the debris reach, the free-surface crest) through the
committed eye/target and check every `|u|,|v| < 1`, in the STATIC pre-flight. In a block wall example the
plan's secondary camera put the large structure's downstream base corner at `v = -1.10` and cut
off at `x ~ 1.30`, so most of the debris dispersal the plan claimed that camera would make
"unambiguous" fell outside the frame. Caught before the run, it costs one arithmetic pass;
caught after, it costs a 180-frame replay (~20 min: the renderer spawns one subprocess per frame, ~6-7 s each incl. OptiX init, regardless of reconstruction backend).

## `recon_sigma` is INERT whenever splashsurf runs — the live kernel is `ss_smoothing_length`

The surface reconstruction has two backends and they read different width parameters.
`recon_sigma` belongs to the histogram FALLBACK; when `pysplashsurf` imports and no
`splashsurf failed` line appears in the log, backend A ran and `recon_sigma` was inert for
every delivered frame. `ss_smoothing_length` is the live kernel, expressed in PARTICLE RADII
(`spacing/2`), so `ss_smoothing_length = 2.0` at `spacing = 0.002` is a 2 mm kernel — exactly
1.0x the marker spacing. Raising `recon_sigma` alone changes nothing you can see. Set BOTH to
the same physical width so the dormant fallback carries the same setting.

## Size the kernel against the field's ACTUAL packing, not against `spacing`

A kernel at 1.0x the marker spacing is adequate only for a field that has self-compacted below
it. A Newtonian liquid compacts to 1.0-1.4 mm nearest-neighbour at 2 mm spacing (21-27
neighbours within 4 mm) and renders as a smooth column at 1.0x. A CRM/elastic-SPH field sits at
its REST spacing (1.9-2.6 mm, 10-18 neighbours) and the same kernel cuts it into per-marker
beads: the isosurface, not the physics, is what a reviewer then calls "granular". In a viscous outflow example
that cost a full iteration to diagnose and another to fix. Choose the width by sweeping the
retained `frames/P_*.npy` dumps offline and counting connected components of the output mesh —
components collapse and largest-component share saturates at a knee (1.6x spacing there);
beyond the knee you start smoothing shapes that are physically correct, such as a repose slope.
The sweep costs no simulation and settles the number with evidence instead of taste.

## Markers CLAMPED at the computational-domain faces are still DRAWN — and they freeze

Chrono clamps an escaping SPH marker to the computational-domain AABB rather than deleting it,
so the ejected population that `d0_multiplier` 1.0 produces ends up parked ON the domain faces
and stays there for the rest of the run. Feed the raw marker array to the surface
reconstruction and those parked markers are reconstructed every frame at the same coordinates:
the airborne droplet field goes **pixel-frozen** while the free surface below still ripples.
In one fluid-impact test, the video reviewer caught this by frame differencing —
detached-droplet mask IoU 0.99 frame-to-frame over t=1.80–2.20 s against 0.017–0.038 mean
|dGray| above the water, versus 7.1–10.4 inside it. It reads to a viewer as fluid leaking
through a wall, so the VLM misattributes it to containment and the numeric traps all pass
(the run's T4 seal leak was 0.32 % against a 1.0 % bound the whole time).

Confirm it from `run.log` before believing any wall-leak report: if the raw marker extents
match the declared domain faces to ~1e-4 m, they are clamped, not leaking.

Exclude them from the DRAWN field only — never from the solved field or any witness
statistic:

- drop markers within ~1e-3 m of any computational-domain face,
- drop markers outside the fluid footprint + a small margin (0.05 m worked),
- print the excluded count per frame so the exclusion is auditable, and
- stage the filtered field into a temporary tree so the hash-bound `frames/` cache is only
  ever READ.

Verify on the arrangement still that the filter did not carve holes in the surface or delete
legitimate spray: a paired fluid impact example measured 99.7 % of the nominal fluid footprint retained and the
crown droplets intact at the splash peak.

## Masking interior fluid: a solved column WIDER than the drawn skin composites OUTSIDE it

A visual-only container mesh is not a collision boundary and does not clip anything. If the
solved fluid column is wider than the drawn skin anywhere along its path, the reconstruction
renders sauce hanging outside the bottle — a viscous outflow example's first frame showed a solid red collar
round the shoulder, where the minted skin's radius (0.0224-0.0407 m) was under the 0.046 m
column's 0.0325 m half-diagonal. Measure the skin's radius profile against the column over the
WHOLE path before trusting an "the body hides it" claim; a charge repositioned into the wide
part fixes frame 0 and the collar re-forms the moment the fluid descends. The cheap, honest fix
is a render-side clip at the drawn mouth rim (`fluid_render_clip_z`): only solved markers at or
below the rim enter the reconstruction, an opaque container hides its contents exactly as a real
one does, and every witness keeps reading the UNMASKED arrays. State that separation in the
script, because a clip plane that coincides with a detector's probe plane invites the reviewer's
question every single time.

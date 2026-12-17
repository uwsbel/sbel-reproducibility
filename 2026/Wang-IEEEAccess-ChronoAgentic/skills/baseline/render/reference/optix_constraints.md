# OptiX rendering constraints and workarounds

Deep reference for `skills/baseline/render/SKILL.md`. Read when a scene uses
unusual visual shapes, external meshes, textures, optical effects, or changing
lighting. Ordinary primitive scenes do not need this file.

## Visual shapes the OptiX sensor SILENTLY DROPS

The sensor renderer does not implement every `ChVisualShape*` the Irrlicht path did. A shape
it cannot draw is **not an error** — no exception, no warning, no log line. The body is there
in the physics and simply invisible in every frame, so the defect only surfaces at the
first-frame check, and only if you are looking for a specific object rather than "does the
scene look plausible".

| Shape | Behaviour under the sensor | Build it as instead |
|---|---|---|
| `ChVisualShapeCone` | silently not drawn | a cone `ChTriangleMeshConnected` on a `ChVisualShapeTriangleMeshConnected` |
| `ChVisualShapeSpring` | silently not drawn | N small fixed render-proxy spheres repositioned from solved endpoints each step |
| `ChVisualShapePointPoint` family (line/segment/path) | silently not drawn | a bead chain, same pattern |
| `ChVisualShapeCapsule` | silently not drawn | the capsule's own union: one `ChVisualShapeCylinder` on the segment + one `ChVisualShapeSphere` of the tube radius at each end |

**The capsule is the expensive one, because `AddCapsuleGeometry` looks like it works.**
`chrono.AddCapsuleGeometry(body, mat, r, h, pos, rot, True, vismat)` attaches a perfectly
valid, visible shape (probed on this build: `IsVisible True`, 1 material, correct radius and
height) and the collision side behaves exactly as documented — but
`ChOptixEngine::ConstructScene` (`src/chrono_sensor/optix/ChOptixEngine.cpp:671`) dispatches
visual shapes through box / sphere / cylinder / mesh branches by `dynamic_pointer_cast`, and

```cpp
} else if (auto capsule_shape = std::dynamic_pointer_cast<ChVisualShapeCapsule>(shape)) {
}
```

is **empty**: the shape is enumerated and discarded. A hoop rendering example built a regulation basketball
hoop from 48 tangential capsules; every witness passed, the ball fell through a rim the
collision system agreed was there, and the rim was absent from every frame.

Draw it as the union a capsule *is* — a cylinder on the segment plus a sphere of the tube
radius at each endpoint. The spheres ARE the hemispherical caps, so the drawn surface equals
the collision surface point for point, and the cylinder's flat end faces (which render
near-black) are buried inside them. Keep the collision shape untouched with
`visualization=False`:

```python
chrono.AddCapsuleGeometry(rim, mat, r_tube, seg.GetLength(),
                          fr.GetPos(), fr.GetRot(), False)     # COLLISION only — never drawn
cyl = chrono.ChVisualShapeCylinder(r_tube, seg.GetLength())    # the drawn union, same geometry
cyl.AddMaterial(vis)
rim.AddVisualShape(cyl, fr)
for pe in (seg.GetEndA(), seg.GetEndB()):
    sph = chrono.ChVisualShapeSphere(r_tube)                   # the two hemispherical caps
    sph.AddMaterial(vis)
    rim.AddVisualShape(sph, chrono.ChFramed(pe, chrono.QUNIT))
```

`AddCapsuleGeometry`'s `height` is the CYLINDRICAL portion only
(`ChCapsule(0.012, 0.0315372).GetBoundingBox().Size().z = 0.0555372 = h + 2r`), so a chain of
them built on chord lengths overlaps at every joint and leaves no gaps.

**Related, same build: `chrono.AddTorusGeometry` does not build a torus.**
`ChUtilsCreators.cpp:533` composes `QuatFromAngleY(-alpha) * QuatFromAngleX(CH_PI_2)`, which
leaves every capsule's axis parallel to −Y — a cage of parallel capsules standing on a circle,
not a tube following it. Build the ring yourself from `ChLineSegment` chords, whose
`GetFrame()` already puts local +Z along the chord with the origin at its midpoint.

The bead-chain pattern is the general workaround for every point-to-point visual, and it
composes with the pre-build rule below — the beads are created at scene build and only
`SetPos`ed inside the loop:

```python
beads = []                                              # a string / spring / cable the sensor CAN draw
for i in range(60):
    b = chrono.ChBodyEasySphere(0.005, 1000, True, False)   # visual only: no collision
    b.SetFixed(True)                                    # never simulated — placed by hand each step
    sys.Add(b)                                          # at BUILD time, before the first step
    beads.append(b)
...
for i, bead_proxy in enumerate(beads):                  # inside loop: solved visual mirror only
    f = i / float(len(beads) - 1)
    bead_proxy.SetPos(chrono.ChVector3d(0, 0, z_top - f * length))  # lint-ok: review proxy from solved state
```

The bead bodies are render proxies only: their coordinates are derived from already
solved endpoints and never feed a contact, load, constraint, or telemetry channel.
The marker tells REVIEW the setter drives a proxy; it is not an escape hatch for a
physical protagonist.

## A greyscale texture file draws NOTHING — and colour is not a fallback

The silent-drop rule above extends past geometry to the *texture file itself*. A PNG saved
as single-channel greyscale (PIL mode `L`) is loaded without complaint and then rendered as
no surface at all: the body still occludes light, so it casts a correct shadow, but nothing
is drawn where it stands. A shadow with no object above it is the signature — and it is
very easy to misread as a missing body, a placement bug, or a camera problem.

Measured: a 0.24 m cube textured with the stock `textures/cubetexture_borders.png`
was invisible in both cameras across a whole iteration while its physics ran correctly
(it tumbled, it logged, it cast a box shadow on the hill). Pixels at its projected location
measured as *shadowed grass* — same chroma, same texture variance, 0.58× luminance.

**`cubetexture_borders.png` is the ONLY mode-`L` file in the entire stock texture set**, and
its RGB twin `cubetexture_borders_ref.png` sits beside it at the identical 640×480 — the trap
is one wrong character in a filename. Verify any texture you have not used before:

```python
from PIL import Image
Image.open(chrono.GetChronoDataFile("textures/<name>")).mode   # must be RGB or RGBA, never "L"
```

### `SetKdTexture` OVERRIDES `SetDiffuseColor` on the same material

Setting both on one `ChVisualMaterial` is not a tint — the map wins outright and the colour
never reaches the frame. In the same run a ball meant to be basketball orange rendered
red-and-white because `redwhite.png` was set beside the orange diffuse. Pick one path:

- **a texture that already carries the colour**, or
- **diffuse-only** (`SetDiffuseColor` + `SetRoughness`, no `SetKdTexture`) — this is the
  reliable path, and the one to reach for when the stock set has no map for your object.

Diffuse-only costs you surface markings, and a smooth-shaded sphere has no readable
rotation. Restore it with **visual-only geometry**: a hill contact example added two near-black
`ChVisualShapeCylinder(r + 0.004, 0.018)` belts on the z and x axes as seams, giving an
orange ball whose spin reads at 56 px. Attach them with `AddVisualShape` — they carry no
collision, mass or inertia, so the trajectory is bit-identical (verified: the repaired
iteration's CSV was md5-identical to the one before it).

## What the OptiX sensor CAN and CANNOT do with light

Reflections work; light transport *through* them does not. This line decides whether an optics
scenario is buildable at all, so check it before designing one.

**Works — specular reflection as an IMAGE.** A `ChVisualMaterial` with `SetMetallic(1.0)` and a
low `SetRoughness` is a mirror, and the path tracer renders a full, detailed reflection in it
(verified: a mirror-smooth water surface renders a full reflection of the scenery behind it,
matching shape, colour and shading, and tracks it frame by frame as the sun moves).

**`SetRoughness(0.0)` is a SINGULARITY that silently DISABLES the mirror ray.** "Low" must not be zero. Under the LEGACY integrator the traced direction is
`next_dir = reflect(ray_dir, world_normal)` (`camera_legacy_shader.cuh:140`), so the halfway
vector *is* the normal and `NdH == 1` exactly. The GGX term at `shader_utils.cuh:59` then
evaluates `rough_sqr / (NdH*NdH*(rough_sqr - 1) + 1)^2` = `0/0` → NaN, `:209` does
`clamp(NaN,0,1) -> 0`, the contribution falls under `importance_cutoff`, and the reflection ray
at `:237` is **never traced**. `mirror_reflection_color` stays 0 and only direct + ambient
survive, so the glass renders as a flat view-independent card — with no error, no NaN in any
CSV channel, and a clean exit. A mirror example burned a full record run on this: its on-axis vs
off-axis luminance ratio measured 1.1563 against a `>= 2.0` bound. Use **`SetRoughness(0.05)`**
for a mirror: at r=0.05 the partial contribution clamps to 1, the ray is traced along the exact
same `reflect()` direction, and the image stays sharp — this is a numerical enabler, not a gloss
change. A plan that commits `roughness: 0.0` in `## current_contract.materials` is a plan defect;
amend the literal so a later iteration cannot restore the singular value.

**Does NOT work — a mirror CASTING light.** A bright patch thrown onto a wall by reflected
sunlight is specular→diffuse transport, and it never appears:

- With a **point light** it *cannot*: a point light has zero area, so a unidirectional path
  tracer samples it through a specular bounce with probability zero.
- With `AddRectangleLight` (finite area, so it *could* be hit) the same scene gave only extreme
  sampling noise at any brightness that lit the room at all.

**Does NOT work — a visible beam in air.** No participating medium, so a shaft or beam of light
cannot be drawn. `cam.SetUseFog` is global haze, not a beam.

**Does NOT work — refraction.** No IOR, hence no see-through bending and no caustics
(`feature/fsi/reference/rendering.md`).

Practical consequence: a scenario that asks to SEE a beam, or to see a surface lit *by* a
reflection, has no honest build. A beam hitting a pond and refracting under it, and sunlight off
a mirror lighting a room, are both blocked on exactly this, while a reflection seen as an image
in still water renders cleanly.

**The drawn-geometry workaround, and the one thing it cannot show.** An optics scenario can still
be built honestly by solving the optics offline and DRAWING the solved result as ordinary emissive-
looking geometry (thin bright slabs for the beam, one small box per spectral band). A prism example
accepted on exactly this: Sellmeier + Snell + Fresnel computed in-script, the fan and the spectrum
band placed from solved coordinates, every angle a computed quantity. Declare it as
`motion_authority: static_scene_with_solved_state_proxies` and disclose it in the plan — it is not
scripted motion evading physics, because there is no dynamics channel to evade.

What that build CANNOT show is anything drawn *inside* a body: there is no transparency, so a
"glass" prism renders as an opaque solid and occludes it. Measured in the prism example: the prism interior
sat flat at 50-56 lum while the incident and exit slabs rendered at 210-244, so the eight drawn
in-glass segments were invisible and the transit read as a pure-black bar. Two independent reviewers
reported it; it is cosmetic only when no objective bounds the interior. So put every scored feature
OUTSIDE the solid — entry, bent exit, and a straight unrefracted ghost beside it all read fine — and
never write an objective that depends on seeing the path within the glass.

**Correction and its sharp edge — transparency DOES work, but it is per SURFACE and depth-capped.**
The prism example’s interpretation above ("there is no transparency") is too strong: `ChVisualMaterial.SetOpacity`
IS honoured by the sensor. `camera_legacy_shader.cuh:413-460` spawns a straight-through ray at
*every* surface hit with `contrib_to_pixel *= (1 - opacity)` and `depth + 1`, gated on
`depth + 1 < params.max_depth`, where `max_depth` is `ChSensorManager::m_optix_reflections`
(default **9**, `ChSensorManager.cpp:37`). So the transmitted fraction is `(1 - opacity)^(2N)` for N
nested solids on the ray, not `(1 - opacity)`, and once the chain exhausts 9 recursions while still
inside geometry the pixel returns BLACK — the failure looks exactly like "no transparency".

This burned an iteration in a lens example. A biconvex lens built as a stepped stack of 33 coaxial
cylinders on the true sagitta profile presented 66 surfaces on the axis, blew the recursion budget,
and rendered as an opaque ribbed puck (disc interior luminance 58 against a 169 bench, zero stripe
crossings through the disc) while the *rim*, where a ray crosses fewest pieces, stayed brightest —
that radius-dependent darkening is the diagnostic signature of this bug. Note the trap in the
reasoning that produced it: stacking the slabs along **z** does not give "one slab per half", because
a near-axial eye ray travels *along* z and therefore crosses every slab. Every solid coaxial cylinder
contains the axis, so no N and no arrangement of solid coaxial primitives can hold a uniform opacity.

**The fix that works:** build the transparent solid as ONE closed `ChTriangleMeshConnected`, which
presents exactly two surfaces at any radius, so transmission is a uniform `(1 - opacity)^2` and the
true profile survives (the lens example: 1632 triangles, `SetBackfaceCull(False)`, one explicit outward
normal and `ChVector3i(k,k,k)` index triple per face). Annuli that exclude the axis are the other
legal shape. After the build, certify it from RENDERED luminance, never from the construction
argument — and pick a statistic that can actually fail: the lens example first shipped a
"through/bare luminance" print that is an alpha *blend* (`0.64*L_card + 0.36*L_glass`) and so can
never equal the `(1-opacity)^2 = 0.64` it was being compared against. The certificate that worked was
alpha-independent and structural — mid-level stripe crossings visible through the disc: 0 when
opaque, 38 against a 38.2 straight-through prediction once fixed.

## Lights cannot be moved after creation — animate by fanning frames out to subprocesses

This is an OptiX-specific replay limitation, not an OS-based backend selection.
Use the report-selected backend and retain the authoritative controller process,
physics-ready barrier and first-frame barrier. Rendering child processes must only
replay the feature owner's complete solved visual snapshots. [Offline pool discipline](offline_render_pool.md) owns
child deadlines, bounded retries and output validation.

`AddPointLight` / `AddDirectionalLight` return an `unsigned int` ID, and the only mutators
(`ModifyPointLight`, `ModifyDirectionalLight`) take a `ChOptixLight`, **which is not exposed to
the Python bindings**. Rebuilding `ChSensorManager` in-process to get a new light aborts with
`cudaErrorIllegalAddress`. So any scene whose LIGHTING changes over time is rendered the same way
a deforming-geometry scene is: **one frame per OS subprocess**, each building its own manager and
its own fixed light (a sunrise, or any scene where the sun angle changes). The controller
recognises this pattern via the marker `# offline-render: one frame per subprocess`.

**The marker alone does NOT satisfy the controller — declare the render PROFILE too.** `pipeline_ctl.py advance` refuses the launch outright with *"offline/multi-process
rendering requires `# pipeline-profile: cached-snapshot-render-v1` and a first-frame barrier after
frame zero; silent fallback to repeated physics is forbidden"*. The message names the fix but the
gate bites only at LAUNCH, after codegen and lint have both passed clean, so it reads as a late
surprise. Declaring it is not a comment: the script must actually SOLVE ONCE, persist every replay
snapshot, `rec.physics_ready(...)` after the numeric evidence is closed and flushed, render FRAME
ZERO only, `rec.first_frame_done(...)`, and render the remaining cached frames after the controller
resumes the same PID — branching on `rec.physics_cache_reused()`. Write the profile marker into the
script the moment you choose the subprocess pattern, not after a rejected launch.

**A render-only edit does NOT generally preserve `physics_core_hash`.**
`pipeline_fingerprints.source_without_render()` blanks the BODIES of `# >>> pipeline-render-only >>>`
regions but emits one line per source line, so the hash is **line-structure sensitive**: inserting a
detector block changes it even when every inserted line sits inside a region. Only an IN-PLACE
literal edit that adds and removes no lines (a lone radiance value, say) preserves the hash and lets
the controller restore the cached solve. Plan for this: batch structural render changes into the
iteration that re-solves anyway, and keep photometric knob-turning to pure literal edits afterwards.

**The assembled `.mp4` ignores the plan's `playback_fps`.** `scripts/media/pipeline_postprocess.py`
assembles every camera at its own `DEFAULT_FPS` (30); nothing reads a plan-side playback rate. In
a lake reflection example a plan committing `playback_fps: 8` over an 8.0 s event got a 65-frame clip encoded at
30 fps — 2.17 s of video replaying the event 3.75x fast. It stayed legible there, but a plan whose
scored motion is near the ~5%-of-frame perception floor can lose its event to this alone. Either
size the frame count so 30 fps gives the playback you want, or state in the plan that the delivered
rate is 30 regardless of `playback_fps` — do not assume the committed value reaches the encoder.

**The frame subprocess re-executes YOUR script, so it must not need the recording module.**
The child is launched on the same `simulation.py` and re-runs it from the top until it reaches the
render dispatch. In the lake reflection example the script imported `pipeline_runtime` at module scope, which only the
parent has on `sys.path` (the controller puts it there via `scripts/pipeline/pipeline_worker.py`). Every one
of the 130 children therefore died with `ModuleNotFoundError: No module named 'pipeline_runtime'`,
the parent then read a patch CSV no child had written, and the worker exited 1 — **after physics had
already passed**, burning the whole iteration. Import the recording module (and anything else
review-only) *below* the render dispatch, so a child exits before reaching it; that is the same
shape the stripped deliverable already has.

Two consequences worth wiring in at the same time: **check each child's returncode** and fail
naming the first dead `(frame, camera)` rather than discarding it, and **verify the frame/patch
outputs exist** before reading them — a missing first frame otherwise makes `first_frame_done`
return False silently, which is how the failure above presented in the log.

**`AddDirectionalLight(color, elevation, azimuth)` IS a sun position — in RADIANS.**
Source, not memory: `src/chrono_sensor/optix/scene/ChScene.cpp:86` builds
`light_dir = {cos(el)·cos(az), cos(el)·sin(az), sin(el)}`, and `ChScene.h:67` documents both as
the angles the light comes *from*. So `elevation` is the solar altitude and `azimuth` the bearing
CCW from +X, exactly as you would state a sun position — pass them through `math.radians()` at the
call site. **This entry previously claimed the opposite** ("the angle is the direction the light
*points*"), on the evidence of a sweep from −7 to +26 that rendered black at both ends and lit only
in the middle. That is the signature of DEGREES passed into a radians parameter: −7 rad and +26 rad
wrap the unit circle, and only the values near the middle of the sweep happen to land with
`sin(el) > 0`. The fix is `math.radians()`, not abandoning the directional light. Verified in
a directional light example, which places a 64-light solar disc at elevation 75° / azimuth 0° and measures the resulting
ground shadow to 0.2 mm of the analytic `x = −cot(e)·z` prediction.

A far-away point light (60–90 m at scene scale) still works and is what the older demos here use,
but it is no longer the recommended way to make a sun: its rays are only *near*-parallel, so
penumbra width is set by the distance you happened to pick rather than by a stated solar disc.

**Only the LEGACY integrator sums a multi-light bank.** `camera_legacy_shader.cuh:297` accumulates
over all lights; `camera_path_shader.cuh:115` *assigns* `prd_camera->color` inside its light loop
and zeroes it on an occluded sample. An N-light soft-shadow bank therefore renders correctly on
`integrator=LEGACY` and silently collapses on `PATH`. Ambient is added only when GI is off
(`+= use_gi ? gi : ambient`), so a scene whose umbra IS the ambient term must keep
`use_diffuse_reflect=False`.

## Two mesh mistakes that read as lighting bugs

**Triangle winding sets the normal, and the normal decides which side is lit.** For a heightfield
laid out row-major with `a=j*NX+i, b=a+1, c=a+NX, d=c+1`, the winding `[a,c,b]` gives
`cross((0,dy,0),(dx,0,0)) = (0,0,−dx·dy)` — pointing *down into the ground*. A terrain built that
way renders **black whenever the sun is up, and lit only while the sun is below the horizon**,
which looks like a broken light rig and is a broken mesh. Use `[a,b,c]` and `[b,d,c]`.

**`SetAmbientLight` takes a `ChVector3f`, not a `ChColor`** — passing a colour raises `TypeError`
inside the scene call.


## The LEGACY `NdL²` falloff clips sun-facing WALLS while the calibrated floor sits on target

Exposure solved against one surface does not transfer to another with a different normal.
The legacy shader's falloff goes as `NdL²`, so for a low sun the ratio between a wall facing
into the sun and the floor is the SQUARE of the ratio a physical `cos` law would give.

A sunlit scene example burned two iterations on this. Sun at elevation 18°, `light_dir (0.402, 0.862, 0.309)`:
the floor's `NdL` is `sin(18°) = 0.309`, but the back wall's inner normal is `+y`, giving
`NdL = 0.862`. That is `(0.862/0.309)² = 7.78×` the floor's direct irradiance — where the true
`cos` ratio is only 2.8×. With the gain calibrated so the floor read 120 counts, the wall at the
same 0.42 albedo saturated at `[255, 255, 239]`: a flat, detail-free slab over ~10% of the frame.

Two consequences worth internalising:

- **Solve the exposure for the BRIGHTEST lit surface in frame, not the scored one.** Enumerate
  every lit surface's `NdL`, take the max, and check `gain · NdL² · Kd` against 255 there before
  committing the gain. Anchoring on the measured frame works well — the sunlit scene example's model reproduced
  the wall to under one count.
- **When the gain is pinned by a calibration gate, move the ALBEDO of the offending surface, not
  the gain.** Dropping the gain by the required 0.45× would have dragged the calibrated floor
  from 119.8 to ~90, outside its committed band, re-opening a closed gate. Splitting the back
  wall's albedo out of the shared row (0.42 -> 0.190) fixed it with one value, left every scored
  floor quantity untouched, and — with GI off — could not feed any scored quantity at all.
  Note the cost: two interior walls then carry different finishes, a scene-design artifact
  forced by the shader, and worth disclosing in the plan.

## Spot-cone semantics, and why a road-pool witness must be placed by `h/d^3`

**The two cone angles are FULL angles, and the shader halves them.** `ChOptixSpotLight.cuh:31`
cuts off at `2*angle > angle_range`; `:76` computes
`angle_intense = clamp(rate*(angle_range - 2*angle), 0, 1)^2` with `rate = 1/(angle_range -
angle_falloff_start)`. So **core half-angle = `angle_falloff_start`/2** and **cutoff half-angle =
`angle_range`/2** — `0.30 / 0.60` is a +-8.6 deg core in a +-17 deg cone, narrower than any real
headlamp, not the "34 deg beam with a 17 deg core" the numbers look like. Intensity is NOT
normalised over the cone, so widening costs nothing on axis: a headlight rendering example went to `0.70 / 1.40`
(+-20 / +-40 deg) and gained wall wash for free.

**Place a road-illuminance witness by the physics, not by eye.** Illuminance on the road goes as
`cos(incidence)/d^2 ~ h/d^3` for a lamp at height `h`, so a headlight pool peaks CLOSE to the car.
The headlight rendering example committed a scored quad 8-14 m ahead of the chassis and measured **0.00582** there — exactly
the UNLIT in-bore road level; the quad sat outside the pool entirely and `w_beam_gain` read 0.9948
against a 2.0 gate while the beam was working perfectly 4 m nearer. Measured medians at radiance 1.0:
+2..8 **0.01035**, +4..10 **0.00874**, +8..14 **0.00582**.

**A closed-form model over-predicts a perspective quad's pixel MEDIAN.** The same run's analytic
`photometry_model` predicted 0.130 where the render gave 0.0073 — an ~18x miss — because a quad drawn
in perspective is dominated by its far, dim end, which the closed form averages away. Fit a
**per-pixel** model instead (back-project each pixel to the road plane, per-lamp `d`, `cos` incidence,
the exact shader cone term) against retained frames and quote its residual; the headlight rendering example's did, matched the
delivered render to 1.3%, and turned a third failed render into a pre-launch correction.

**Derive the radiance from a TWO-SIDED interval.** Solve the floor and the clipping bound together —
`median(R) = baseline + beta*R` for the floor, and the fitted p99 kept under the 1.0 white point for
the top. The headlight rendering example got `R in [5.4, 7.3]` and committed 7.0. Two things that interval will NOT cover, and
that you should expect to see clip anyway: the brightest fraction of a percent of the scored quad
(bound the p99, not the max), and any FACE-ON surface the witness never looks at — a portal face 19.5 m
ahead blew to pure white for 2.3 s. That is structural to an untone-mapped `64/d^2` spot, not a knob
error: dropping to the interval floor cuts such a surface only ~1.3x.

## A clipping witness must test ANY channel, not all three

A `w_clip_frac`-style witness written as "all three channels > 250" is structurally blind to the
thing it exists for: clipping is per-channel, and a saturated warm surface pins R and G while B
sits at 239. In a sunlit scene example that witness read **0.00064** and PASSED while the any-channel figure on
the identical pixels was **0.1040** — 162× over — so a full solve and render were spent on a frame
whose headline defect the run's own instrumentation reported as clean. Use any-channel (or
luminance); print the all-three and luminance figures beside it for audit, never instead of it.
Also scope the region: a whole-frame fraction includes the sky, so a later sky brightening turns
the witness into a sky detector. State the precondition wherever the witness is committed.

## A light sealed inside its own bodywork is silently black at any intensity

`CheckVisibleAndSampleSpotLight` (`ChOptixSpotLight.cuh:52-79`) has three exits: `NdL < 0`,
`2*angle > angle_range`, and `prd_occ.occluded`. The occlusion ray runs from every lit point
toward the light with `TERMINATE_ON_FIRST_HIT`, and on a hit sets `light_sample.L = 0, pdf = 0,
return false` — **zero regardless of colour**. So an emitter placed a few centimetres inside a
vehicle hull emits nothing, and no error is raised anywhere.

In a vehicle following example both headlights sat at chassis-local x = 2.05 m while the Sedan's visual hull at
that emitter's own (y = ±0.68, z = 0.095) is at x = **2.1288** — 79 mm inside the bumper. Cost:
three iterations chasing the light path (cone angles, `NdL`, GGX lobe width, attenuation, aim —
all measured fine) before anyone questioned the emitter's own position.

**The diagnostic signature is unmistakable once you know it: sweep the intensity knob over
several decades and the measured patch does not move by one part in 10^6.** Attenuation, aim
and lobe-width faults all stay MONOTONE in intensity; only occlusion (or a light that never
reached the scene) is bit-identical. Two cheap discriminators, both worth building in:
- a **positive control** — add a bright light 1 m from the target with clear line of sight. If
  the control moves the metric and the real emitter does not, the shader path is fine and the
  fault is in emitter placement/creation.
- a **build-time clearance gate** — cast the emitter ray at the hull mesh and assert an EVEN
  crossing count (outside) with a standoff margin. Cheap, deterministic, and it fails at build
  instead of after a full solve and render.

Do NOT clamp the emitter to the mesh **AABB**: a rounded nose means the AABB front face is far
outside the actual surface at the emitter's own (y, z). On the same Sedan the AABB max x is
2.412, so even 2.362 is still inside the shell. Clearance is a property of the surface **along
the emitter ray**, not of the bounding box.

## Sensor offset poses compose against the REFERENCE frame, not the COM

`ChOptixEngine.cpp:789` builds every sensor pose as `GetParent()->GetVisualModelFrame() *
offsetPose`. On a `ChBodyAuxRef` — which every `veh.*` chassis is — that is the **reference**
frame, not the COM frame `GetPos()` returns. On the `veh.Sedan` chassis they differ by 0.200 m
(`GetPos()` z 0.725, `GetFrameRefToAbs()` z 0.525).

Build a camera offset from `GetPos()` and every camera sits 0.200 m off. In a vehicle following example that put
a scored 22,690 px patch 271 px away from the mirror it was supposed to measure, onto the door
and wheel — which produced *exactly* the same knob-independent reading as the enclosed-emitter
bug above and masked it for an extra iteration. Two independent faults, one indistinguishable
symptom.

Related trap in the same family: `GetVisualModelFrame().GetPos()` returns **by value** and
gives garbage in x when chained. Use the reference-returning `GetFrameRefToAbs().GetPos()`.

### A pixel witness must classify by the plan's declared test, never a frozen luminance threshold

A review-only detector that measures a rendered extent has to segment the subject from the
background. If the plan declares the test — "band pixels are found by CHROMA, `R > 1.45*G`,
never by luminance" — that test is the contract, and ANDing anything else into it silently
changes the measurand.

Measured: the classifier was

```python
band = (lum[row] > modes[2]) & (rgb[row][:, 0] > 1.45 * np.maximum(rgb[row][:, 1], 1))
```

where `modes` came from an Otsu split of the FIRST buffered frame and was never updated
(`if not modes:`). The extra luminance term made the measured span track SHADING rather than
geometry: across the same 17 baseline frames the logged mid-span width moved 0.63 % while the
rendered span moved ~15 %, so the witness read an 11.47 % disagreement against its own log and
failed a run whose physics was correct. The sibling detector on the other camera, aggregating
the identical frame list, read 837.2 px against 835 predicted — which is what proved the
window, frame set and camera pipeline innocent.

Two properties make this expensive to diagnose:

- **A frozen threshold agrees at t=0 and drifts afterwards.** Frame 0 measured +1.17 %, so a
  single-still replay "passes" while the windowed mean fails. Any static explanation
  (a chroma test clipping shaded edges, a bad row index) is falsified by that same frame —
  spend the evidence on the time dependence instead.
- **A shading-coupled classifier degrades exactly where the scene changes**, i.e. in the
  window the witness cares about, so the failure looks like a physics excursion.

Rules:

- Segment with the plan's declared test and nothing else. If a luminance/Otsu split is needed
  for a separation guard, keep it OUT of the pixel classification.
- Recompute any adaptive threshold per frame, or do not use one.
- When a rendered witness disagrees with the trajectory, print the rendered extent beside the
  SAME frame's logged value for at least the first frame of each window. That one diagnostic
  localised this defect; the aggregate numbers alone could not.
- Cross-check against a second detector that shares the frame list before suspecting physics.

## A `ChVisualShapeBox` with ZERO materials is INVISIBLE to the OptiX sensor

A drumhead example rendered a first frame in which the committed floor slab simply was not
there: the drums, pedestal and posts stood in bare background gray with no ground
contact and no cast shadows. The arrangement reviewer re-projected the plan's own
camera, found the floor's pixels squarely inside the frame, and sampled the constant
background value at every one of them. The exit code was 0 and every other body drew
correctly — a **silent whole-body loss**.

The cause is an asymmetry in the OptiX pipeline's material handling:
`ChOptixPipeline::GetBoxMaterial` sets `num_blended_materials = mat_list.size()`,
so a box carrying zero `ChVisualMaterial`s blends over ZERO materials and shades to
nothing, while `GetCylinderMaterial` hardcodes `= 1`. That is exactly why the
cylinders (posts, pedestal) rendered without any material and the scene's only
zero-material box did not. `AddVisualShape` with visualization enabled is NOT
sufficient — a box needs a material.

**Rule: every `ChVisualShapeBox` you add gets an explicit material or colour.**
One statement is enough, and it takes the shape from 0 materials to 1:

```python
floor.GetVisualShape(0).SetColor(chrono.ChColor(0.62, 0.60, 0.56))
```

This bites hardest on ground planes, because a bare `ChBodyEasyBox` floor is the
most common zero-material box in a generated scene and its loss removes every
ground-contact cue the arrangement review depends on. Audit the whole scene for
other bare boxes at the same time; cylinders and the head/tile mirrors are immune.

Observed cost of this defect: one full authoritative re-solve (~35 min) after an otherwise
accepted physics run, because the defect is only visible at the first-frame barrier
and the fix necessarily changes `physics_core_hash` on a script with no render-only
regions.

## Visual-only bodies do not require collision

Verified on PyChrono 10.0 OptiX: `ChBody` plus `AddVisualShape(shape, ChFramed(...))`
renders without collision geometry, including several offset shapes on one body.
Do not add collision shapes or lock joints solely to make a contact-free visual
appear; those can change the scored dynamics. A real independently colliding rod
or axle still needs its physical body/shape/constraint representation.

An invisible `ChBodyEasyBox(..., visualize=True, collide=True)` was instead traced
to a missing contact material and collision-system initialization after bodies
were added. For contact scenes, pass the material and initialize the backend before
adding bodies. For visual-only bodies, keep explicit visual materials/colors as
required above. Texture access may use the house spelling
`body.GetVisualModel().GetShape(0).SetTexture(...)`; `GetVisualShape(0)` is equivalent.

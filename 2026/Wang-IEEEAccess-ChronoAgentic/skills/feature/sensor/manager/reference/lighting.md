# Reference: Scene Lighting

Part of the sensor_manager skill — read when adding scene lighting for a camera-based
sensor demo (lidar / GPS / IMU need none).

## Scene Lighting

Lighting matters for the CAMERA sensor only (lidar, GPS, and IMU do not
render the scene and need no lights). The 9.0.0-era truth demos light a camera scene
with only point lights (and, optionally, one area light):

```python
# AddPointLight: (ChVector3f position, ChColor color, float range)
intensity = 1.0
manager.scene.AddPointLight(
    chrono.ChVector3f(2, 2.5, 100),
    chrono.ChColor(intensity, intensity, intensity),
    500.0,
)

# Soft/area light. NAME DIFFERS BY VERSION (pychrono_10_deltas.md):
#   9.0.x:  manager.scene.AddAreaLight(pos, color, range, x_dir, y_dir)
#   10.0:   manager.scene.AddRectangleLight(...)  (or AddDiskLight(...)) — AddAreaLight is GONE.
#           10.0 also adds AddDirectionalLight / AddSpotLight / AddEnvironmentLight.
manager.scene.AddRectangleLight(          # 10.0 default; use AddAreaLight on the 9.0.1 back-catalog
    chrono.ChVector3f(0, 0, 4),
    chrono.ChColor(intensity, intensity, intensity),
    500.0,
    chrono.ChVector3f(1, 0, 0),
    chrono.ChVector3f(0, -1, 0),
)
```

A few point lights spread across the scene is the canonical, sufficient setup;
mirror the ground truth and prefer this.

## N point lights cast N shadows PER BODY — count them at the first-frame gate

(Cost an iteration in `dzhanibekov_effect`, 2026-08-10.) Every `AddPointLight` casts its
own shadow, so three point lights over three objects rendered **nine** shadow shapes on
the floor. Each is a correct hard shadow, but for a sparse scene on a plain floor the
duplicated set reads as extra objects — precisely the "how many things are in this scene"
question the stage-4 VLM answers, so it invites a false arrangement defect.

This only bites when shadows land on a large empty surface in frame. A cluttered scene
hides them, and outdoor/vehicle demos with one dominant key light never see it. When the
floor IS visible and mostly empty:

```python
manager.scene.SetAmbientLight(chrono.ChVector3f(0.42, 0.42, 0.46))   # ambient does the fill — it casts NO shadow
manager.scene.AddPointLight(chrono.ChVector3f(2.2, -3.0, 3.4), chrono.ChColor(1, 1, 1), 500.0)   # ONE key light -> exactly one shadow per body
```

`SetAmbientLight(ChVector3f)` is introspection-verified present on `pychrono10` (10.0).
It fills the shaded faces that
the dropped fill/rim lights were there for, at zero shadow cost. **At the first-frame
check, count shadows against bodies** — a 2:1 or 3:1 ratio is this defect, not a physics one.

## Introspect-first optional light APIs

`SetAmbientLight`, `SetBackground`, and `AddDirectionalLight` do not appear in
any 9.0.0-era truth sensor demo; on the 9.0.x builds
`manager.scene.AddDirectionalLight` did not exist at all (introspection
returned `False`), while 10.0 adds it (see the table below). Do not write any
of them from memory. If you believe one is needed, introspect the actual
signature first:

```
manager = sens.ChSensorManager(sys)
print([m for m in dir(manager.scene) if 'Light' in m or 'Background' in m])
# then: help(manager.scene.<the method you confirmed exists>)
```

Only emit a method that introspection confirms exists on the running build, and
prefer `AddPointLight` / `AddRectangleLight` (9.0.x: `AddAreaLight`) — the
ground-truth-shaped path.

Verified on the local conda **9.0.1** build (2026-07-01, `outdoor_proving_ground`);
expected-good on 10.0 (`sens.Background` / `BackgroundMode_GRADIENT` are unchanged
per the deltas table, but this recipe is not re-verified there): a
daylight gradient sky needs the mode set EXPLICITLY — `sens.Background()` defaults to
`BackgroundMode_SOLID_COLOR`, which silently ignores `color_horizon`:

```python
bg = sens.Background(); bg.mode = sens.BackgroundMode_GRADIENT   # default SOLID_COLOR ignores the horizon color
bg.color_zenith = chrono.ChVector3f(0.30, 0.45, 0.68)
bg.color_horizon = chrono.ChVector3f(0.72, 0.76, 0.80)
manager.scene.SetBackground(bg)
```

## Dark scenes: ambient, intensity and camera side

A "dark room" is an exposure budget, not a vibe. Three rules, each measured in a dark room example:

- `SetAmbientLight` is gamma-mapped — `L = 255*(ambient*albedo)^(1/2.2)`. `0.02` renders as
  **L 38-40** (a lit room); `5e-4` renders as **L 7**. Compute it, do not eyeball it.
- There is no `intensity` parameter. Bake the power into the `ChColor` you pass; a separate
  intensity value alongside it is silently dropped and the emitter runs at 1.0.
- A directional beam lights only the faces turned toward it. Put record cameras on the emitter's
  side of the subjects — a camera opposite the beam films unlit backs and reads as "the render is
  broken" when only the viewpoint is.

Full worked numbers and the failure modes: `skills/feature/assets/reference/generated_mesh_traps.md`
§10b and §10c.

## `const_color=True` (the DEFAULT) makes `max_range` a NO-OP

`AddPointLight(pos, color, max_range, const_color=True)` — that last argument defaults to
**True**, and while it is True the distance falloff is never applied, so `max_range` does
nothing at all. Measured directly in a rotating optic example, single
point light at z 26 over a mid-grey plane, near-black ambient:

| `max_range` | `const_color=True` (default) | `const_color=False` |
|---|---|---|
| 4.0   | L 222.64 under lamp / 83.79 far | L 8.00 / 6.67 |
| 60.0  | L 222.64 / 83.79 | L 58.28 / 10.06 |
| 400.0 | L 222.64 / 83.79 | L 255.00 / 46.58 |

The `const_color=True` rows are **byte-identical across a 100x range change**.
An earlier `max_range^2 / (d^2 + max_range^2)` half-power-distance model did not
explain the measured `const_color=False` rows below; it is not an established
falloff law. For the later shader-grounded inverse-square case and exposure repair,
read [attenuation and gain](#const_colortrue-deletes-the-pool-of-light-and-the-fix-needs-a-gain).
Keep photometric predictions bound to the actual renderer/integrator and evidence.

**To confine a light's reach you must pass `const_color=False`.** Lowering `max_range` alone is
inert, and it fails silently in the most expensive way: in the rotating optic example a plan cut the lantern lamp's
`max_range` from 60 to 4.0 to stop it flooding the sea 50 m away, grounded that decision in the
falloff source, and the delivered frame moved the far sea by **0.12 L against a 0.002 L noise
floor** — the parameter was passed faithfully and did nothing. Reading `SamplePointLight` in
`shader_utils.cuh` is not enough to catch this, because the guard that skips the falloff lives on
the `const_color` flag rather than in that function's arithmetic; only an A/B render at two
`max_range` values settles it. **A/B any photometric lever at two values before building a plan's
predicted luminances on it.**

Two corollaries, both paid for on the same run:

- **`const_color=False` is proven live but is NOT quantitatively characterised.** The A/B rows
  above do not fit `falloff * I_true`: at `max_range` 4.0 the realized irradiance is 6.6e-4 of the
  `const_color=True` value where the formula predicts 0.023, and at 400 it *exceeds* the
  `const_color=True` value. So do not commit predicted luminances derived from it — that is how a
  second unvalidated model gets baked into a plan.
- **Prefer a lever that needs no photometric model at all.** Deleting an emitter, or occluding it
  with geometry that already exists, has an exactly predictable result: zero irradiance and zero
  shadow. In the rotating optic example two model-based attempts to dim a lamp's reach failed (one inert, one
  mispredicted by 3.2x) and the third attempt — deleting the emitter outright — landed every one of
  five photometric gates within 0.05 of prediction on the first try. When an emitter lights nothing
  the scene is scored on, removing it beats retuning it.

**Shadows and lit lobes are BOTH features that can read as geometry, and a dark-only gate misses
half of them.** The rotating optic example gated "no dark shadow feature prominent enough to read as an object",
closed that at a measured 1.000, and shipped with a *bright* lamp lobe covering 50% of the visible
sea that no photometric region touched. It was judged legitimate only because of polarity: a light
terminator is brightest at its outer boundary and decays inward, and its chromaticity matches the
emitter, whereas a shoal or landmass is brightest in its interior and carries its own albedo. Gate
region pairs on BOTH sides of every strong terminator you create, and put at least one probe in the
camera-side foreground — the region a camera sees most of and a world-coordinate gate list most
easily omits.

## A spot light's LIT CONE is `angle_range/2`, not `angle_falloff_start`

`AddSpotLight(pos, color, max_range, light_dir, angle_falloff_start, angle_range)` — the region
that actually renders lit is the half-angle **`angle_range / 2`**. Measured in
a rotating optic example by inverse-projecting the realized footprint from
the render: `angle_range` 0.08 gave a lit half-angle of 0.040 rad, and 0.16 gave 0.080 rad. The
pool is a **hard-edged plateau**, not a soft gradient — luminance jumps 33 -> 55 in one pixel step
and the bounding box is identical at thresholds 48 and 50 — so there is no soft penumbra to
account for the missing extent.

Size a lit footprint from `angle_range/2` and nothing else. Deriving it from
`angle_falloff_start` overstates the pool: that plan predicted a 24 x 10 m footprint, rendered
11.9 x 6.6 m, and failed its own `min_width_fraction` gate at 0.069 instead of the projected
0.0865.

**The confound that will mislead you once.** The first attempt to fit this law used a single
iteration in which `angle_falloff_start` happened to equal `angle_range / 2` exactly (0.04 and
0.08). Both rules fit that data, `angle_falloff_start` was written into the plan contract as the
governing quantity, and the next iteration's realized/declared ratio came out at 0.549 instead of
the predicted 0.80 — the frame passed its gate anyway, so a wrong rule nearly shipped as a
verified one. Never fit this from one exposure: change `angle_range` and
`angle_falloff_start` by DIFFERENT factors, or check whether the two happen to coincide before
concluding which one drove the result.

## A fixed emitter + a rotating OCCLUDER = a sweeping beam (the only way to move light here)

No emitter can be moved or re-aimed from Python — but you can move what BLOCKS it, and that
sweeps the lit patch. Put the emitter inside opaque, physics-driven geometry with an aperture; as
that body turns, the lit region turns with it. This is how a real lighthouse works and it keeps
both rules intact: the emitter is an emitter, the occluder is real scored geometry rather than a
light proxy, and the motion comes from the solver.

Measured in a rotating optic example — fixed point light at z 26 inside a
torque-driven drum, ~110 deg aperture, over a flat sea:

| t (s) | drum angle | lit sector azimuth | sector concentration |
|---|---|---|---|
| 8.0  | 2.3 deg   | 90.6 deg  | 0.750 |
| 9.5  | 91.2 deg  | 179.4 deg | 0.752 |
| 11.0 | 180.6 deg | 268.6 deg | 0.752 |
| 12.5 | 270.4 deg | 358.3 deg | 0.750 |

The offset is a constant 88 deg (the aperture's bearing in the body frame) and the sector completes
one revolution per rotation period. Against an unoccluded control the same annulus reads
concentration 0.002 at mean L 70 — a uniform ring — versus 0.75 at mean L 28 with the drum: the
occluder is doing the work.

**The occluder must not be `SetFixed(True)`.** The renderer bakes fixed-body transforms, so
`SetRot` on a fixed body moves nothing on screen: the first version of this probe used a fixed
shell and produced byte-identical frames at all four azimuths — correctly occluded, never sweeping.
Drive the occluder as a real body (a motor, a joint, gravity) and the shadow follows.

Shadow casting from ordinary geometry is what makes this work, and it is reliable: on the same run
a reflector wing's shadow was measured reaching 73 m across the sea, and four gallery posts cast
wedges to the frame edge. What is still impossible is the volumetric shaft between lamp and
surface — there is no participating-media scattering — so design the visible result as a swept
patch ON a surface, and state that limit rather than faking the shaft with a mesh.

## Build an occluder as ONE SOLID SHELL, never a ring of flat panels

The rotating-occluder trick above only works if the occluder is optically continuous. A ring of
flat, square-cut boxes is not, and the failure is a slow one to diagnose because it looks like a
sizing problem and answers to sizing changes — partially.

A rotating optic example enclosed a gallery with eight box panels on an
octagon at apothem 3.20 m. Two separate closure lengths matter and the obvious one is wrong:

- centreline octagon side: `2 * 3.20 * tan(22.5 deg)` = 2.6510 m
- **outer-face** side, for a panel 0.10 m thick: `2 * 3.25 * tan(22.5 deg)` = **2.6924 m**

At 2.50 m each corner left a 0.151 m gap and a lamp inside leaked onto the near sea, brighter
(p99.9 L 76) than the swept beam it was meant to frame (51). Lengthening to 2.80 m — past *both*
closure figures, with 0.054 m of overlap per end — improved the leak metric from 2.448 to 1.749 but
**did not seal it**: square-cut ends meeting at 45 degrees leave a residual wedge at every corner,
so 206 of 717 frames still failed, in eight phase-locked bursts 45 degrees apart on the corner
azimuths, plus 4236 pixels lit in every frame. Length was not the lever, and a third length edit
would have been pure thrash.

**So: make an enclosure that must not leak a single body of revolution** — a cylinder, or an
annular tube — and cut the aperture out of it. Reserve panelled rings for decoration that no
photometric claim depends on. When you do inherit a panelled one, the tell is a defect that is
**periodic in the rotation and locked to the corner azimuths** rather than to the aperture; measure
a per-pixel minimum across all frames to separate the permanent leak from the phase-locked part
before you touch a dimension.

## Never model a light as a vertical shape

A light source is an emitter, never geometry. Do **not** stand a cylinder, cone, capsule,
wedge or tall thin box in the scene to "show" a light, a beam, a bulb, a glow or a shaft —
not as a visual shape, not as a semi-transparent proxy, not attached to the emitter.

- Want the emitter visible? Place the `AddPointLight` / `AddSpotLight` / `AddRectangleLight`
  at the position and let the lit surfaces carry it. Nothing else is needed.
- A lamp that is a real scored object in the plan's inventory (floor lamp, desk lamp) is
  furniture: it exists because the inventory says so, its geometry comes from its mesh or
  its primitive record, and it is still lit by a separate emitter. That is the only vertical
  shape that may sit at a light position, and it is never *representing* the light.
- Volumetric beams are not renderable this way anyway — a transparent cone/wedge in the OptiX
  path reads as a solid object to the stage-4 VLM, exactly like the N-shadows defect above,
  and invites a false arrangement defect ("what is the pillar in the middle of the room?").

If a scene needs a visible beam, treat it as an unrenderable request at plan time and say so;
do not fake it with a mesh.

## Common Mistakes

| Wrong | Correct | Why |
|-------|---------|-----|
| `AddPointLight(chrono.ChVector3d(...), ...)` | `AddPointLight(chrono.ChVector3f(...), ...)` | Light position must be `ChVector3f`, NOT `ChVector3d` |
| `manager.scene.AddAreaLight(...)` (10.0) | `manager.scene.AddRectangleLight(...)` / `AddDiskLight(...)` | `AddAreaLight` was renamed/removed in 10.0 (present in 9.0.x). See `baseline/pipeline/reference/pychrono_10_deltas.md`. |
| `manager.scene.AddDirectionalLight(...)` on 9.0.0 | introspect first; prefer `AddPointLight` | Not present in the 9.0.0 build — but IS present in 10.0 (`AddDirectionalLight/AddSpotLight/AddEnvironmentLight` all added). |
| `SetAmbientLight(...)` / `SetBackground(...)` from memory | introspect the signature, or omit | Unverified vs 9.0.0 ground truth — do not guess args |
| adding lights for a lidar / GPS / IMU scene | omit lights entirely | Only the camera renders; non-rendering sensors need no lighting |
| a cylinder/cone/wedge visual shape standing in for a light, bulb or beam | emitter only (`AddPointLight`/`AddSpotLight`/…), no geometry | A light is not an object; the proxy renders as a solid body and the stage-4 VLM scores it as one |

## Mirroring the camera side mirrors the whole lighting rig

Flipping a scene's viewing side (`-Y` -> `+Y`) is not just a camera edit. Everything
whose job is defined RELATIVE to the camera has to move with it:

- **lights** — a key light left on the old side is now behind the subject, and if a
  backdrop sits between them it is fully occluded;
- **backdrop / cyclorama panels** — a panel whose declared job is "behind the subject"
  becomes a screen IN FRONT of it, hiding the scene entirely;
- any other camera-relative prop (flags, fill cards, gobos).

In a driven stack example a user answer flipped the camera side; the amendment mirrored the cameras
and missed both the lights and the backdrop, and the defect was caught by CODEGEN
reading the plan rather than by the render — a mirrored-camera plan that still lists
its lights on the old side is self-inconsistent on paper, so check it at PLAN time.

When a plan declares a camera side, state each light and panel position as a function
of that side, so a later flip cannot leave half the rig behind.

## A key light behind the subject prints a magnified GHOST on the backdrop

A spring press example staged two spring assemblies at different depths against a vertical
backdrop, with the key at `[-0.8, -1.5, 2.1]`. In the record camera the upper
station's rod, coil and hand projected onto the backdrop as a sharp, magnified
shadow sitting between the two real assemblies — it reads as a THIRD spring
assembly. The arrangement reviewer caught it; Gemini then described the scene's
depth relations wrongly, consistent with being misled by the extra silhouette.

The magnification is the point: a light closer to the subject than the backdrop is
a point projector, so the shadow is scaled by `d_light_to_backdrop /
d_light_to_subject` and lands beside the object rather than under it. A shadow that
is roughly object-sized reads as a shadow; one that is 1.5x and displaced reads as
another object.

**Test before you commit the rig:** for each key light, project the subject's silhouette
onto every large flat surface behind it. If a projected silhouette lands inside the
record camera's frame and is not obviously attached to its caster, move the light
toward the camera axis (shadow falls behind the object), push the backdrop back, or
drop the backdrop's shadow reception. Do not fix it by removing the light — flat
lighting costs more legibility than the ghost costs.

This is cosmetic and never justifies burning an accepted record run; fix it in the
NEXT iteration's rig, or record it as a known limitation.

## `const_color=True` deletes the pool of light, and the fix needs a gain

`ChOptixPointLight.cuh` computes `geom_term = (const_color) ? 1.0f : atten_scale/(dist*dist)`.
With `const_color=True` a point light has **no distance attenuation at all**:
brightness falls only as the `NdL` term, so a night street reads as an unbounded
gradient wash with no pool edge anywhere in frame. In a streetlight shadow example the whole 40 x 30 m
road ran 111 to 174 displayed luma corner-to-nadir (0.376 linear) where inverse
square over the same lamp ranges predicts ~19x. A first-frame reviewer correctly
rejected it against a "clear pool of light" objective.

Three things make the repair non-obvious, and all three cost a round if missed:

- **Turning attenuation on is not enough — it needs an exposure gain.** The
  ambient floor is *not* attenuated while the direct term is divided by ~18, so
  a shadow-vs-lit luma ratio gets *worse*, not better. In the streetlight shadow example the lever alone
  moved W1 from 0.2196 to 0.611 against a `<= 0.45` bound — a fail. Shipping it
  with a 6.5x gain on the lamp colour restored 0.317. Bound the gain on both
  sides from measured artifacts: below by the contrast witness, above by the
  brightest surface's clipping headroom.
- **`max_range` is not an independent shape knob.** `atten_scale = 0.01*R^2`
  (`ChScene.cpp`) and `geom = atten_scale/d^2`, so only the product
  `0.01*R^2*gain` reaches the shader — `R` and the gain are degenerate. The
  `1/d^2` *shape* is the entire lever.
- **The luminaire will blow out**, since `geom*gain` is enormous a few
  centimetres under the head. That is what a streetlight looks like from below;
  measure the clipped-pixel count and where it lands before calling it a defect
  (0.116% of frame with 16 px inside the subject box was accepted).

Re-light the retained linear frame buffer offline to predict the new exposure
(`lin_new = amb + (lin_old - amb) * geom(d) * gain`) rather than guessing, and
validate the model first by reproducing a known measured value from the same
buffer.

## Background argument types

`Background.color_zenith`, `Background.color_horizon` and `SetAmbientLight` use
`ChVector3f`; `AddPointLight` and `AddDirectionalLight` use `ChColor`. Mixing them
raises a setup-time TypeError. Set `BackgroundMode_GRADIENT` explicitly for a
gradient; `env_tex` is a string and is unused in gradient mode.

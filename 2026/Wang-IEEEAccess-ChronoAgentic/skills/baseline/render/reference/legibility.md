# Making correct physics legible on video

Every rule here comes from a scene whose simulation was already right and whose video review
still came back negative. The failure mode is always the same shape: a quantity that is real in
the CSV and under the resolution of the picture. Read this when a VLM review says "nothing
moves", "it appears static", "it floats", or "the motion is jerky" about a run whose numbers you
trust.

The one-line rule: **size the scene from the picture, then check the physics still holds — not
the other way round.** A 1.8 mm deflection and a 4.5 m flight are equally invisible if the
first is five pixels and the second is eight pixels wide.

---

## 1. The perception floor is about 5 % of the frame, not one pixel

Motion smaller than roughly 5 % of the frame dimension is reported as "completely static", and
the report is *not* unreasonable — it is what the frames show. Measured calibrations, by class
of motion:

| motion class | real, measured | on screen | how it was read |
|---|---|---|---|
| small-angle sway of a slender member | 8 mm, 0.25 deg | 1.5 px | "absolutely no motion" |
| long flight of a small light object | 4.5 m of flight | 8 px wide | "completely static" |
| low-amplitude rocking on uneven support | 2.4 deg | ~10 px | "remains perfectly level" |
| settling drop of a body onto its support | 140 mm on a 920 mm body | ~50 px | "already resting" |
| beam sag under load | 1.8 mm | 5 px | correctly read as straight |

The settling drop is the cleanest datum: 140 mm of travel over three quarters of a second was
called static; **300 mm was not**. That is the working threshold.

**Before rendering, compute the pixel size of the thing the scene is about.** Print it next to
the physical value — `px_per_m = width_px / (2 * dist * tan(fov/2))`. If it is under ~30 px of
travel, no amount of re-running will help.

**`px_per_m` is an ALONG-AXIS scale and does NOT apply to a lateral extent.** It sizes a length
lying square to the optical axis. A feature whose extent runs along some direction `yhat` is
foreshortened by how much of `yhat` points down the camera's optical axis `ahat`:

```
px = length * px_per_m * sqrt(1 - dot(yhat, ahat)**2)
```

so anything near end-on collapses. On a lane camera with axis `(0, 0.98984, -0.14220)` the
cross-lane direction kept only `0.1418` of its scale: a planned 0.010 m board line projected to
**0.5 px** and a 0.060 m spot to **21 x 3 px**. Evaluate the factor per axis before choosing a
marking's width, and widen the lateral dimension by `1/sqrt(...)` to reach the same pixel size.

## 2. Fix it by resizing the SCENE, and re-derive the physics at the new size

Moving the camera closer is the first move but it is usually not enough, because the subject and
the thing it must be compared against are at different scales. Change the *object* until the
effect is inherently visible, then check the new object is still physical. Three cases where the
governing quantity, not taste, decides what the object has to be:

- **A cantilever's visible deflection is set by `k = 3EI/L`.** If the section is too stiff to
  sway at the driving force, no camera makes it sway. Re-solve for the radius that gives an
  amplitude above the perception floor, then confirm the resulting natural period is still
  sensible for the object you are claiming to show.
- **Visible stretch is `sigma_rup / E` and nothing else** — the *material* is the requirement.
  At 0.4 GPa rupture strain is 3 % (invisible at ~22 px); at 0.10 GPa it is 18 %. If a scene must
  show stretching, the modulus is not a free parameter.
- **Rocking amplitude on an uneven support is the non-planarity of the contact heights**,
  `delta = (hA + hC) - (hB + hD)`. Scattered bumps partly cancel; one broad mound under ONE
  support point makes `delta` the mound's own height.

## 3. Slow the shutter, not the simulation

Capturing at 60–120 Hz and assembling at 30 fps plays the same physics at 1/2 to 1/4 speed. It
changes no number in the report and is the cheapest fix available for anything fast:

```python
CAP_HZ, PLAY_FPS = 60, 30
cam = sens.ChCameraSensor(body, CAP_HZ, pose, 1280, 720, fov)
...
# the controller assembles cam/sensor_x.mp4 at PLAY_FPS after this worker exits
```

Count the frames the event actually occupies before rendering: an event lasting 0.5 s is fifteen
frames at 1:1, which is not enough frames for a claim like "accelerates as it approaches" to
exist in at all. Anything under ~6 frames reads as a jump cut.

**It cuts both ways.** Over-slowing a low-frequency motion stretches it below the perception
floor in the time domain — a 218 mm excursion spread over 6.9 s was still called "completely
static". If the shot contains both a fast thing and a slow thing, slowing helps one and hurts
the other; 2x is usually the compromise. Sample the CSV at `CAP_HZ`, not at 30, or the per-frame
numbers you print stop matching the video.

## 4. Never let the camera cancel the motion the scene is about

A camera that tracks its subject keeps it large and centred and **removes exactly the motion
being shown**. A tracking shot of a body that is airborne part of the time is reported as
stationary-and-bouncing-in-place, and its intermittent ground contact is reported as levitation.
Both are correct readings of that shot. Pin the camera and put stationary references in frame.

The shadow deserves its own note: with a fixed camera, the gap between an object and its shadow
is how a viewer reads contact — a detached shadow is read as floating, whatever the contact
forces say.

## 5. Decoration lands in the silhouette

A negative claim ("does not bend", "stays level") is read off the subject's outline, and any
ornament attached near the region of interest joins that outline. Ornament kicked out of plane
on either side of the region under review will be read as the subject deforming, even when the
subject is straight to within a few pixels. Keep decoration away from the region being read, and
lay it flat.

Related: a negative claim needs a **clean edge**. Put the subject against the sky rather than
against textured ground, so straight can be seen to be straight.

## 6. A VLM attributes motion to whatever object it thinks it is looking at

Two similar-looking objects near each other in frame get merged, and the merged pair takes the
motion state of whichever one the reviewer locked onto — so a moving subject beside a similar
static one is reported as static. If two objects in your scene could be confused and only one is
supposed to move, make them look nothing alike: differ in thickness, colour and orientation, and
push the static one to the frame edge while the moving one crosses the open middle.

## 7. A scale reference must not also be an obstacle

Objects placed to give the subject a readable size belong **beside** the path, not on it. A
reference sitting on the trajectory gets clipped, and the impulse shows up as an abrupt speed
change in exactly the quantity the scene was built to show smoothly.

## 8. Check the aftermath — it is the last and strongest image

Post-event motion is read back onto the event. A clip that runs on until the pieces settle into
a shape the scene is supposed to exclude gets marked on that shape, and the timestamps do not
protect you: a configuration reached seconds *after* an event is routinely described as
preceding it. Cut while the evidence you want is the freshest thing on screen.

## 9. Two silent bugs that look exactly like this

Before rewriting a scene for legibility, rule these out — both produce "the physics looks wrong"
with a clean exit code:

- **A `ChBody` assembled by hand has collision OFF.** With visual shapes only, other bodies pass
  straight through it while any applied force field still acts, so the subject oscillates through
  the obstacle instead of striking it. On video that time-averages into "travels at a constant
  speed". `EnableCollision(True)` is mandatory on any `ChBody()` you build yourself; the
  constructor has no collide flag.
- **Buoyancy applied as `rho_w V g - m g`.** The system already applies `-m g`, so subtracting
  the weight again nets ~0.91 g *downward* and the "floating" body sinks. Accumulate the whole
  Archimedes force, `rho_w V g`, and let gravity be gravity.

Both were found by reading the *frames*, not the logs. And a script that prints a conclusion
("the speed rises monotonically as r falls") unconditionally, above a table showing otherwise,
has not measured anything — a claim that is not computed is not a measurement.

## 10. Confirm the failure before you fix it

A VLM reviewer is not deterministic: measured over repeated reviews of a byte-identical video,
the overall verdict flipped 22 % of the time and per-field disagreement ran 9.9 %. Scenes have
been "fixed" by re-reviewing them and changing nothing.

**Run the review three times and take the majority per FIELD before touching the scene, and
again after.** Fields are voted independently, because the noise is per-field. Hours have been
spent rewriting scenes that had nothing wrong with them.

### A single-channel VLM claim about a RATE, a RATIO or an ONSET is not yet a defect

Non-determinism is only half of it. Three times in one campaign the reviewer has been contradicted
outright by frame-level measurement, and every time on a **magnitude it had to infer across sampled
frames** — never on something a single frame shows:

| reported | measured on the frames |
|---|---|
| the barrow "visibly pitches up and down in a repeating cycle" | the tray's top edge sits at `y = 330 px` in **362 of 362 frames**; total centroid motion 0.85 px. What cycles is the wheel's *appearance* at its 0.276 Hz rotation rate. |
| the book slides "at a constant velocity, no deceleration visible" | per-played-frame centroid step falls **14.7 → 9.6 → 6.6 → ~3 px**, a 4.7:1 on-picture ratio against a physical 4.94:1. On a 1-sample-per-video-second grid only two intervals fall inside the slide, and they read **1.56:1** — almost certainly where the claim came from. |
| the puck "has not come to a complete stop" | frames 200-270 are **pixel-identical** — 71 frames, 2.37 s of dead still. What is absent is a distinct *halt event*: the final approach moves 0.5-1.0 px/frame, so motion fades out rather than arriving at a stop. |

The reviewer sees a coarse sample of the video and no telemetry. A claim it can only reach by
differencing two sampled frames — a rate, a ratio between two phases, the instant something starts
or stops — inherits that grid. **Corroborate before you act**: measure the per-frame centroid (or
edge) displacement over the played frames and put it next to the CSV. Only a disagreement that
survives both is a defect.

The planning half of the same rule: **when the scored standard IS a rate change, compose the scene
so the change is legible across many played frames**, not across two. Capture fast and play slow
(§3), and count how many *played* frames the deceleration itself occupies — a 4.9:1 speed ratio
spread over four frames is a claim the picture cannot carry, and "stops" needs a visible arrival,
not an asymptote. Where the motion genuinely fades to nothing, expect the reviewer to say it never
stopped, and answer that in the plan with a stop-and-stay witness rather than by re-rendering.

## 11. Render-side techniques that reliably flip a legibility failure

Each of these was confirmed by majority-of-3 on a re-rendered video:

- **Ramp the load, keep the release fast.** An event that reaches equilibrium in a handful of
  frames reads as a jump cut. A smoothstep force ramp over ~1 s plus 60 Hz capture at 30 fps
  gives the loading phase enough frames to exist in, while the release itself stays sharp.
- **An arc must show its ASCENDING leg.** Released at apex height, a body is "dropped, not
  thrown", however parabolic the descent. Release low, with the vertical component sized so the
  climb occupies the first third of the flight.
- **Rotation of a featureless surface of revolution is unobservable.** Markings attached to the
  body frame ARE the spin; without them a spinning sphere is a static image. Distribute a dozen
  high-contrast patches on a Fibonacci lattice.
- **Elongation without thinning reads as the puller moving, not the subject straining.** Where
  the renderer cannot resize a shape after build, pre-create thinner proxy variants and swap them
  in as strain approaches rupture — the waist appears where the break is about to happen, which
  is what necking is.
- **Animated surface colour is legal only as a texture on a rotating body** (see
  `skills/feature/assets/reference/generated_mesh_traps.md` #17 and #20 — emissive colour is a
  no-op). Tilt the spin axis off the texture's symmetry axis, or the pattern maps onto itself and
  the result is judged a static image.
- **A standing structure should be DRAWN along its visible length**, with tracers stationed
  across it streaming at a legible apparent speed. Distributing tracers by time-of-flight puts
  most of them outside the frame at any real jet speed.
- **An angle-equality claim is read off the SHAPE of the projected patch.** A grazing hit smears
  the patch into a streak that looks unlawful even when the angles are exact; solve the surface
  normal (`n = normalize(d_wanted - source_dir)`) so the reflected beam strikes its target
  squarely.

## 11b. One px/m over a scene whose depth varies is not a projection

A legibility budget that converts world metres to pixels with a single `px_per_m` scale is only
valid when every landmark sits at the same optical depth. For a subject travelling along the
optical axis — a throw, a kick, a drive away from the camera — the depth varies and the uniform
scale silently misplaces every column.

Measured: the plan's table used one 81.66 px/m over a flight whose true depth runs
**19.8 → 23.9 m**, putting its predicted `u` columns 40–90 px off. The review agent caught it by
rebuilding the pinhole and segmenting the render: ball centre measured (126, 519) vs predicted
(126.4, 520.1), so the projection was right and the TABLE was wrong. The error happened to fall in
the safe direction here — the real right-edge margin was 385 px against a tabulated 314 — but it
is just as able to fall the other way and hide a subject leaving the frame.

Project each landmark through the actual `(eye, aim, fov)` at **its own** depth. If a budget must
be tabulated, tabulate rows with their depths beside them, and have the code project through the
same pose the sensor gets so the witness and the render cannot disagree.

## 11c. A pixel-profile edge detector must average along the EDGE, not the scan's image-perpendicular

A width detector that reads a 10-90 intensity ramp normally samples several parallel scanlines and
averages them to beat noise. The band those scanlines are offset along must be the edge's **world**
tangent, projected. Taking the image-perpendicular of the projected scan direction instead looks
identical in code and is right only where the projection happens to be conformal — which a
perspective camera is not.

Measured: for a book shadow whose edge ran obliquely to the
scan, the two directions differed by **36.9 deg**, so every band offset leaked `sin(36.9 deg) ~ 0.601 px`
*across* the edge. A +/-8 px band became +/-4.8 px of smear and inflated a true 3.2 px ramp to 9.85 px
— reported as 19.173 mm against a 5.981 mm prediction, a 3.2x over-read that reads exactly like a
physics defect. The A/B that isolates it is cheap and decisive: re-run the same detector with
`band = 1` (no averaging at all). Here image-perp/band-9 gave 15.221 mm, band-1 gave 4.900 mm and
band-9-along-the-true-edge gave 4.871 mm — the two corrected reads agreeing to 0.03 mm proved the
band direction was the entire error. Stations whose edges ran nearly parallel to the scan leaked
only 0.014-0.241 px and merely looked like a mild systematic +0.8 to +2.0 px over-read, which is
how the bug survived a first review.

**Rule.** Derive the band direction from the edge's world tangent and project it; never from the
scan's image-perpendicular. When a measured width exceeds prediction by a large factor, run the
`band = 1` A/B BEFORE concluding anything about the physics — a detector-geometry bug and a real
optical defect are indistinguishable from the reported number alone.

### 11c-i. A resolution floor is a property of the RAW ramp at the LOCAL scale

The same run then mis-keyed the floor that decides whether a station is measurable at all. A
`resolution_floor_px` describes the raw rendered ramp a given supersample setting can present, so it
must be compared in that domain, at each station's own projected scale (§11b) — not against a
*reconstructed* width, and not at the hero camera's on-axis `px_per_m`. A shadow edge example reasoned its 2.0 px
floor at 1155.7 px/m and applied it at lateral stations running ~690 px/m, a 1.7x error: one station
predicted 2.51 px reconstructed, measured 2.03 px, and so could neither pass a 2 px absolute band
(by 0.03 px) nor claim the resolution-limited branch. A witness with no admissible outcome is a
contract defect, not a result.

**Rule.** Key every band and every floor to the station's own `scale_j`, and state which domain
(raw ramp vs reconstructed width) each threshold lives in. If a threshold is divided by an
estimator constant such as `K1090` somewhere in the chain, the floor must be divided by it too.

### 11c-ii. Settling a "the witness was relaxed to fit" charge

Widening a tolerance after seeing a failure is indistinguishable from repairing a bad tolerance —
from the amended plan alone. The one test that separates them is to **score the NEW data under the
OLD rule**. In a shadow edge example an amendment re-keyed a band from 2.00 to 2.9111 px after a 0.03 px miss,
which looks exactly like tuning; the reviewer scored the accepted run's stations under the original
2.00 px band, found worst deviations of 1.69/1.05/0.72/0.63/0.95/1.02/1.24/0.79 px — all passing —
and so proved the amendment was inert for the accepted data and the repair was real. Record that
comparison in the report; without it, an accept over an amended bound is not defensible.

## 12. A contrast threshold must be calibrated against a RENDER, not against albedos

A cup drop example set its legibility floor by reading the albedos it had typed into the scene — wall
`[0.28, 0.29, 0.33]`, luminance-weighted **0.2908** — while the OptiX sensor returns
**gamma-encoded** pixels: that same wall rendered at **0.6230**, more than double. Both the
threshold and the plan's composition prose ("the frame's upper third is plain dark wall") were
calibrated against numbers the renderer never displays. Read the surface off a rendered frame
(the barrier still is already there) before writing any number a witness will compare against.

Two consequences worth carrying:

- **The LINEAR ratio between two surfaces is a property of their albedos and is invariant
  under exposure.** With `R(s) = (s·L_fg + 0.05) / (s·L_bg + 0.05)`, `R` has an asymptote at
  that ratio (the cup drop example: 1.5618), so a target above it is unreachable at *any* exposure. When
  a contrast row fails, the only free variable is the other surface's albedo — re-exposing the
  scene cannot get there, and iterating on exposure is a burned iteration by construction.
- **WCAG's 3.0:1 does not apply at these sizes.** SC 1.4.11 is calibrated for small UI
  elements and its own ladder is size-dependent (4.5:1 body text → 3:1 large text); a
  79x141 px subject or a 346 px starburst is past the end of that ladder. The scale-invariant
  *form* of the ratio is right; the threshold has to come from the scene. The cup drop example derived
  **2.0:1** from three measured calibration points on its own frames — 1.105:1 illegible,
  2.28:1 and 2.38:1 both plainly legible.
- **Clipping ONE channel can be the price of the separation the gate demands — measure the
  trade instead of re-deriving it.** A close-up rendering example hit a red-albedo band clipping its red channel
  on the macro camera and tried both escapes. *Trimming the offending channel destroys hue*:
  cutting the near key's red to 1.1 cleared the clip to 0.035 % and rendered the band **beige**,
  because R:G collapsed. *Scaling all channels costs luminance separation*: Rec.709 luma is
  72 % green and the band's green albedo was only 0.25, so the exposure that keeps the hue is
  the one that clips. Retained clipping is legitimate when it is confined to one channel, the
  silhouette and the contrast ratio are untouched, and the second camera is unclipped — but say
  so in the plan with the measurement beside it, or the next reviewer re-litigates it.

- **A near-overhead key light erases a VERTICAL flank, and the albedos will look innocent.**
  A girder example (a 0.100 m-deep steel girder on a ground plate) rendered its camera-facing flank at
  luminance **92.4** against plate **93.1** — a **1.008:1** boundary, below this file's own
  measured-illegible point of 1.105:1 — while both albedos were exactly as planned (plate 0.15/
  0.16/0.18, steel 0.52/0.56/0.62). Nothing in the scene description was wrong. The cause was
  purely **light geometry**: the single key sat at `(0, -12, 45)`, so the ground's `+Z` normal
  collected `44/45.6 = 0.96` of it while the beam's `-Y` flank collected `12/45.6 = 0.26`. A
  member whose scored feature is read off its FLANK needs a light with a large horizontal
  component; a low side fill at `(-25, -30, 18)` moved the boundary to **1.44:1** and flipped
  the contrast to the intended bright-subject-on-dark-plate direction, with the physics
  untouched. Before trusting a plan's "silhouetted against the backdrop" claim, take the dot
  product of the key direction with the surface normal the claim depends on — a ray/occlusion
  result proves the subject is UNOBSTRUCTED and measures nothing at all about TONE.
  Two riders: a fill aimed at a vertical flank also lifts the plate *beneath* the subject
  (the lower boundary reached only 1.18:1 here), so quote both boundaries, not the flattering
  one; and a specular top-edge line is not a substitute for a silhouette — at 2 px it decays to
  1.56:1 by 512 px, so measure the ratio at the size the VLM will actually see.

### 12b. Apply shading gains to LINEAR albedo, then encode — not to encoded pixels

`gain * a**(1/2.2)` is not `(gain * a)**(1/2.2)`, and the difference is about 2x in the
range that matters. In a rope example a contrast repair was derived by reading four per-row
shading gains off a render (rendered px / gamma-encoded old albedo px) and re-applying
them to the new albedo *in encoded space*. It predicted **4.22-7.25:1**; the render
measured **1.81-4.49:1**. The fix still worked only because the chosen colour had 2x of
headroom — the arithmetic did not.

Do it in linear space: un-encode the sampled pixel, divide by the linear albedo to get
the gain, multiply the gain by the NEW linear albedo, then encode once at the end. And
whatever the arithmetic says, re-measure the ratio off an actual render before calling a
legibility defect fixed (this file's rule 12 already says the threshold must be
calibrated against a render; the gain is part of that calibration).

### 12c. A width is not a legibility claim, and a background is part of the measurement

Same run, the cause of the defect above. A geometry change lifted a scored object from
in-front-of-grass to in-front-of-sky and the plan recorded that the legibility budget was
"unchanged" — because the object's rendered WIDTH in px had not changed. Its contrast had
collapsed from a passing 2.36:1 to 1.03:1, below the legible floor, on the one object two
of the four scored fields were read from.

**When a geometry change moves a scored object across a background boundary, every
contrast row that names the old background is stale by construction.** Re-measure them.
And prefer a colour that is *background-robust* (adequate against both sky and ground) over
one tuned to whichever background it happens to sit on — that robustness is exactly the
property whose absence made this failure silent.

## 12c. A semi-transparent shell in front of the target caps the ratio you can reach

A transparent container example drew a glass of water as an opaque contents cylinder inside a semi-transparent
shell, and gated `l1_contents_vs_backdrop_min_ratio: 2.0`. Iteration 001 measured **1.443**
and the plan's own pre-authorised contrast remedies could not fix it — one of them was
*darker* than the colour it replaced.

What the albedo arithmetic could not see: the camera never looks at the contents, it looks at
a composite. Solve the alpha blend from the measured bands instead —

```
I = a·W + (1-a)·V        # W = shell layer, V = what is behind it, a = shell opacity
```

At the delivered `a = 0.22`, the three measured bands (water 149.32, empty glass 154.23,
backdrop 103.47) give **W = 233, V = 125.6**. Two facts follow that no albedo table shows:

- **The near-white shell veil was BRIGHTER than the water it covered.** Every step taken to
  make the contents more legible was being averaged toward the veil, not away from it.
- **It stacks where the target is absent.** Over the empty upper glass the camera sees the
  veil twice (near and far wall), which is what made the empty band *brighter* than the water
  and inverted the waterline cue (L2 = 0.968 — a level line pointing the wrong way).
- **The pre-veil water was only 1.21x the backdrop**, so with the backdrop at 103.5 no contents
  colour could reach 2.0 — it would have needed albedo luma > 1. The reachable ceiling is set
  by the pair, exactly as in §12.

The fix that worked was on all three terms at once: shell opacity 0.22 -> **0.14**, contents
raised in luma at constant hue, and the backdrop darkened 103.5 -> 56.8. Delivered **L1 2.524,
L2 1.383**.

**Rule.** When a gated contrast target sits behind a transparent shell, the shell's opacity is
a first-class variable in that gate — list it beside the two albedos. Solve the composite from
a rendered frame before authoring any remedy literal; a remedy list derived from albedos alone
is not just imprecise here, it can point downhill.

## 13. Requirement shapes this renderer cannot reach

These resisted 3–7 distinct, well-founded attempts each. Recognise them at PLAN time and either
choose a different substrate or state up front that the requirement is out of reach:

- **"Merges into a continuous mass" / "blends at the edges" for SPH.** A marker composite can
  change colour and coverage but never *coalesce*; mesh plus overlay still reads as a pile of
  particles.
- **Motion at or below the perception floor**, at any honest framing. Stick-slip bunching at 8 %
  of a tight frame is still reported as perfectly rigid, and a few pixels of true pre-fracture
  deflection is still reported as clearly bending. Rule 1 is not negotiable by re-rendering.
- **A stationary body in a visibly moving medium.** The waterline necessarily moves, and that
  motion gets attributed to the body rather than to the medium.

## 14. A run-global mid-level threshold breaks where the subject casts its own shadow

An in-frame detector that measures a spatial period by counting mid-level crossings must take
that mid-level from a **local** min/max window, never from one threshold computed over the whole
scan run. A lens example burned an iteration on this. Its magnifier lit by a directional sun casts its
own shadow onto the card it magnifies, displaced from the optical axis by `s * cot(elevation)`;
as the lens descended the shadow edge swept across the measured row and covered the axis for
roughly a third of the run. Across a row that is partly lit and partly shadowed, a run-global
`0.5*(min+max)` sits off the true local 50 % level, and a threshold offset moves rising and
falling crossings in OPPOSITE directions. The half-period spacings then split into a long and a
short cluster, so `2 * median(spacings)` returns `2*s_long` or `2*s_short` instead of
`s_long + s_short`, and it SNAPS between them whenever the band population changes.

The signature to recognise: the measured period **rises while the underlying motion falls**
(28.79 -> 29.97 px while the gap closed monotonically), the measure plateaus a few percent above
its analytic prediction, and a step in the per-band sample count sits exactly at the jump. The
scored channel failed its bound (0.101 against >= 0.12) while the body motion was pristine —
`max |d2s|` of 8.15e-07 — so this reads as a physics failure and is not one.

**Rule.** Take the mid-level from a running min/max over a window sized from the DATA (the lens example
used 2.2x the largest coarse spacing from a first pass over the profile itself, with edge padding
so the window never leaves the run). Sizing that window from the analytic model would make the
detector agree with the model by construction and certify nothing — keep the instrument
independent of the quantity it validates, and expect a reviewer to check exactly that. A band that
straddles a lit/shadowed boundary should also record its per-band sample count every frame, with
a structural floor (>= 4 pooled spacings), so an empty or half-populated band fails loudly instead
of returning a silent `nan`.

## Gate the subject on ITS plane, through the real camera — never a receiving-plane proxy

A hand shadow example burned two iterations on the same arithmetic mistake wearing two different
hats: a legibility bound derived on the wrong plane, or with the wrong projection.

**Iteration 1 — an area fraction derived isotropically.** The plan converted a
`0.2514 m^2` mid-pass shadow into a screen fraction with a single scalar
`px_per_m = 454` (`area * px_per_m^2 / frame_px = 0.056`) and wrote the bound at
`>= 0.05`. But the camera sat at 31.6 deg elevation, which scales the tabletop's `y`
extent by `sin(elev) = 0.524`. The realized fraction was `0.0212` — a third of the
predicted value, below the ~5 % perception floor, and NO frame of the run ever reached
the bound (run max `0.0330`). The bound was unreachable from the moment it was written.

**Iteration 2 — a length gate evaluated on the receiving plane.** The repaired plan
added `finger_gap_is_resolvable` with an explicit 8 px floor, then evaluated it as
`gap_m * px_per_m` using the TABLETOP's `px_per_m = 678.8`. The hand rides `0.180 m`
ABOVE the tabletop, so its own image is at a different scale: the gate reported
`8.87 px` PASS while the directly projected on-screen gap between adjacent fingers was
`7.02 px` — below the very floor the gate was written to enforce, and written
specifically because the previous iteration's hand had been rejected as unreadable.
The gate would not have caught a 2 px-thinner outcome. It passed by construction.

**Rule.** A legibility gate is a statement about PIXELS, so evaluate it in pixels,
by projecting the actual feature through the actual camera:

- Project both endpoints (or all four corners) of the feature at its own depth and
  measure the pixel distance between the projected points. Do not multiply a metric
  size by a `px_per_m` scalar computed for a different plane.
- A `px_per_m` constant is only valid ON the plane it was derived for, at the depth it
  was derived at. Two objects at different heights above the same table have different
  scales. Name the plane in the constant (`px_per_m_at_table`) so the mismatch is
  visible at the point of use.
- For an AREA fraction, an oblique camera foreshortens the receding axis by
  `sin(elevation)`. `area * px_per_m^2` is correct only at nadir. Either carry the
  foreshortening term or, better, rasterize the projected polygon and count pixels.
- Validate the projection model against a MEASURED output before trusting a bound
  derived from it. The hand shadow example's successful repair did exactly this: it rasterized the
  emitter-centre projection and checked it reproduced the previous iteration's measured
  corridor fraction (0.0606 vs 0.0603) and mid-pass blob (0.0213 vs 0.0212) to 0.5 %
  BEFORE re-solving the camera against it.
- Print the directly projected measurement beside the committed expression whenever
  they can differ. The hand shadow example's code agent did this and it is what surfaced the 7.02 px
  reading for the reviewer; asserting only the committed proxy would have shipped a
  silent PASS-by-vacuum.

**The composite-subject corollary.** A subject built from boxes reads as its silhouette,
and the silhouette is set by PROJECTED separations. The hand shadow example's first hand had `0.001 m`
inter-finger gaps — `0.6 px` — with an unopposed thumb `0.014 m` proud and inside the
palm's own x-span, fingers coplanar with the palm, and a forearm 2.5x the palm's
thickness with no wrist taper; it rendered as a stepped plank and the arrangement
review rejected the frame. What fixed it was geometry, not shading: gaps past the pixel
floor, a thumb splayed clear of the palm's span, fingers stepped BELOW the palm plane
for a knuckle, varied finger lengths, and a graded taper. Note also that only the
DISTAL finger row was splayed — the proximal row kept `0.005 m` (~2.7 px) gaps and
stayed visibly fused over half the finger length. Gate every row you intend to read,
not just the one nearest the camera.

**When the frame is mostly not the subject, fix the FRAMING first.** The hand shadow example's shadow
was not small — it filled 35 % of its own scored corridor. The corridor filled only
6.0 % of the frame. Tightening the camera took the corridor to 17.6 % and then 21.4 %
and carried the bound with no change to optics, clearances, or physics. Reach for the
framing lever before magnification (which scales subject AND corridor together, leaving
the fraction invariant), before pitch (bounded — see below), and long before relaxing
the bound.

**A pitch lever has a ceiling you must compute.** Going nadir recovers at most the
`1/sin(elev)` foreshortening, but a subject above the receiving plane eventually
overlaps its own shadow: the hand shadow example measured the hand's image landing `0.057 m` clear at
48 deg, `0.022 m` at 55 deg and `0.009 m` at 60 deg, so past ~49 deg the scored blob
channel dies. Make that a predicate with its own bound rather than a comment, and
evaluate it over EVERY shape in the composite — the hand shadow example's plan evaluated its own
clearance constant on an incomplete shape set (it took the `thumb_meta` corner and
missed `thumb_distal` and `sleeve`), reporting `0.0527` where the true worst-case was
`0.0416`.

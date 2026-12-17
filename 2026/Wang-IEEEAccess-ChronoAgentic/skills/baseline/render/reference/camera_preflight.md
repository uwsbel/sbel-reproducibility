# Camera preflight and trajectory-legibility edge cases

Deep reference for `skills/baseline/render/SKILL.md`. Read when a camera has
occlusion, support-cue, literal-pose, moving-mount, or terminal-containment risk.
The zero-run plan preflight remains the first line of defense.

## Action-box framing
A recurring first-frame failure is a camera parked at a plausible-sounding distance where the
subject is a handful of pixels (a thrown 5 cm stone viewed from 16 m at FOV 1.20 → a 19 m
span → **3 px**, the whole parabola illegible; the still still "showed the scene").
For a tall machine with a moving attachment (tower + rotor, mast + boom), this action box is
the UNION of the fixed support AABB and the attachment's full swept envelope. Aiming at the
support alone can fit every leg while clipping the rotating tip at the top edge.
Take the action extent from the plan's analytic bound or a compatible prior
iteration's CSV. Project it before the first authoritative run; do not launch a
physics-only pass just to discover camera arithmetic. Then:

```python
span = 13.7                                            # action width, incl. the subject
fov  = 1.00                                            # horizontal FOV (rad)
dist = span / (2.0 * math.tan(fov / 2.0)) * 1.15       # 15% margin
elev = math.radians(22.0)                              # 20-25 deg reads as a 3/4 view
aim  = chrono.ChVector3d(cx, 0.0, cz)                  # centre of the action box
eye  = chrono.ChVector3d(aim.x, -dist*math.cos(elev), aim.z + dist*math.sin(elev))
```

Two rules that decide legibility more than any material setting:
- **Any trajectory (parabola, swing, roll-down-a-slope) must be viewed SIDE-ON.** Head-on,
  an arc projects to a line. Elevate 20-25° so the ground reads as a band rather than a
  horizon sliver — level cameras spend two thirds of the frame on empty sky.
- **Subject pixel size is a design constraint.** `px ≈ subject_diameter / span * image_width`;
  under ~10 px nothing reads. A size change always needs a plan amendment and must preserve user-owned dimensions;
  move the camera when the physical size is fixed. Even a ballistic approximation does not
  license changing contact geometry, buoyancy or inertia.
- **A VERTICAL-dominant action must be framed off the vertical FOV, which is smaller.**
  `fov` is the HORIZONTAL angle; the vertical one is `fov * height/width` (0.5625× at 1280×720).
  Solving a drop/climb/bounce span against the horizontal `fov` overshoots the distance by
  ~1.8× and shrinks the subject to nothing:

  ```python
  vspan = 1.12                                           # the action's HEIGHT
  vfov  = fov * 720.0 / 1280.0                           # the vertical FOV follows the aspect
  dist  = vspan / (2.0 * math.tan(vfov / 2.0)) * 1.05    # solve the distance from the HEIGHT
  ```

- Advanced cases — multiple subjects, strong depth variation, overhead roll,
  falsifiability controls, screen-space endpoint checks, and vehicle reference
  frames — are routed to `reference/camera_preflight.md`.

## Additional action-box preflight cases

Use these only when the plan has the named layout or witness condition.

- **With N side-by-side subjects, solve the frame from per-subject AREA fraction, not linear px.**
  (Cost an iteration in `dzhanibekov_effect`, 2026-08-10.) The linear-px test above passes
  easily for a row of subjects — three tumbling bodies measured 218 px each, far over the
  ~40 px floor — while each one still covered only **5.6 % of the frame**, right at the VLM
  perception floor, because the row sets the *width* and every subject then shares it. Check
  the area too: `frac = subject_span^2 / (frame_w_m * frame_h_m)`, and aim for ≥ 10 % per
  subject. The lever is the LAYOUT before the camera — tightening the row's spacing shrinks
  the action box, which buys frame area for every subject at once:

  ```python
  spacing = 0.60                                   # was 0.75; centres never translate, so clearance is exact
  span = 2 * spacing + sweep                       # the ACTION box, not the scene
  fov  = 1.0                                       # narrow the FOV once the box is smaller
  ```

  Cutting spacing 0.75 → 0.60 m and FOV 1.2 → 1.0 rad took each subject from 5.6 % to 10.8 %
  of frame. Only shrink spacing you can prove is safe: here the bodies had zero linear
  velocity and zero applied force, so their centres provably never moved and the only
  clearance to check was the static tumble radius.
- **A subject in an empty world has no scale and no height.** With nothing but the background
  gradient behind it, a body rising and falling reads as a static dot — the viewer has no
  reference to measure against. Any vertical-motion scene gets a floor slab and a back wall
  even when neither touches the subject, and a subject that renders under ~40 px in the first
  frame needs enlarging as well as backing.
- **Containment is decided at the depth the body REACHES, not at the aim plane.** A flat
  half-width `dist * tan(fov/2)` is valid only on the aim plane and on the optical axis; a body
  that ends up nearer the camera is magnified out of a frame the flat check called safe. A toy
  ended at `y = -0.23` (depth 1.03 m, half-width **0.58 m**) against the aim-plane 0.67 m, and
  its front face left the frame at `t ~ 1.36 s` — **the veer toward the camera that the scored
  standard needs is exactly what magnifies the body out of frame.** Project every capture tick
  x every body x all 8 silhouette corners through the pinhole model and take the worst pixel
  margin; a `px_per_m` quoted at `y = 0` under-reads the camera-side flank by ~11 % (219.9 vs
  247.6 px/m in one solve).
- **WHICH image axis the motion lands on is decided by the up-vector, not by the eye/aim pair.**
  A look-at built as `QuatFromAngleZ(yaw) * QuatFromAngleY(pitch)` leaves roll wherever yaw and
  pitch happen to put it; for a straight-DOWN camera that is image-up = world **+X**. In
  an overhead camera example an overhead camera was therefore rolled 90 deg to its own trajectory, so a 1.100 m
  glide ran along the **short** 720 px axis (0.73 m of coverage) and the puck was clipped or
  absent for **57%** of the run, including the entire stop phase. Carry an explicit up-vector
  and solve the roll about the view axis:

  ```python
  q0   = chrono.QuatFromAngleZ(yaw) * chrono.QuatFromAngleY(pitch)   # roll still free
  z0, y0 = q0.Rotate(chrono.ChVector3d(0, 0, 1)), q0.Rotate(chrono.ChVector3d(0, 1, 0))
  roll = math.atan2(-up_hint.Dot(y0), up_hint.Dot(z0))               # 0 for a level side cam
  q    = q0 * chrono.QuatFromAngleX(roll)                            # -90 deg for the overhead one
  ```

  Feed the sensor the **same solved `(eye, q)`** the framing check projects through, so witness
  and renderer cannot disagree; the projection above was validated against the OptiX render to
  within **1.41 px**.
- **A framing witness that cannot fail is not a witness.** The overhead camera example’s legibility row missed
  the rolled camera twice over: its travel bound for that camera was `>= 0.0` — vacuous — and it
  divided travel by the **horizontal** frame width regardless of which image axis the motion
  actually used. An aim-plane frame width in metres cannot see a roll at all. Gate instead on a
  pinhole projection of the body's **8 silhouette corners plus centre**, at each end of the span
  that camera is required to hold, and check three separate things: worst pixel **edge margin**,
  worst **on-screen size** as a fraction of frame width, and **travel along the 1280 px axis**
  (print the 720-px-axis travel beside it). Then **prove the witness falsifiable by running it
  against the rejected pose** — the old overhead pose scores −230.26 px margin and 0.0000
  travel, both FAIL. A camera that genuinely does not gate travel gets a zero floor *and a
  comment saying why*; a camera that does gets a real one.
- **Test a screen-space witness at BOTH ENDS of the motion, and prove the control scores
  differently from the positive case on the SAME frame.** Four fresh ways one silently
  could not fail:
  - **A fallback that fires on the empty case, inverted.** A close-up rendering example's seating row read
    `int(b_rows[0]) if b_rows.size else cam_h - r - 1`. Because the seat was *exact*, jaw
    and rail formed one contiguous run, `b_rows` came back empty, and the fallback recorded
    140 px of gap in every frame — a perfect seat was guaranteed to FAIL. Decide what an
    empty classification MEANS before writing the `else`.
  - **A median over a window whose composition changes with the motion is not a stable
    estimator.** The same row classified the backdrop **vignette** at the frame edges as
    subject. At baseline the outboard window held ~208 rail columns against ~67 vignette
    and the median held; at full stretch the jaws travelled outward leaving ~56 rail
    against ~58 vignette, the median flipped, and it invented a phantom gap under a
    perfectly seated jaw. Bound the window to columns the motion cannot vacate, or
    classify against a measured backdrop tolerance that the vignette actually passes.
  - **A control that never leaves the silhouette is not a control.** A leaf drainage example's
    falsifiability check moved only the scan's *lower endpoint*, so both branches stayed
    on the subject and printed the same 0/64 while the comment claimed it "must NOT score
    zero". Translating the same segment 100 px into empty background scores 64/64 — that
    is the control.
  - **A count that is structurally always zero.** A spring rendering example's "backdrop rows below the
    subject = 0" could not fail: the bench filled every column beneath the subject at every
    pose. Replace an always-true clause with clauses that can go either way — there,
    longest consecutive support run >= 40 rows and lift <= 20 px.
- **A wrapper vehicle's `SetInitPosition` reference is NOT the geometric centre.** For
  `BMW_E90` it is the FRONT AXLE, so a camera centred at `init_x + D/2` sat **1.4 m** too far
  downrange and cut the car's tail off at the left edge of the first frame. Derive framing from
  `chassis.GetPos()` read at runtime (measured `-13.371` against the `-12.0` spawn constant),
  never from the spawn constant, and assert the solved centre against a band so it cannot
  silently drift.

## Six camera/geometry defects exposed by the first-frame barrier

These defects can be caught at the first-frame barrier, before paying for the
remaining render and video review.

**1. Build the look-at from yaw+pitch — `QuatFromVec2Vec` rolls the camera.**
`QuatFromVec2Vec(VECT_X, dir)` returns the *minimal* rotation carrying +X onto the view
direction, which leaves roll completely unconstrained: the horizon comes out tilted at an
arbitrary angle and the whole frame reads as if the world is falling over. Compose the two
angles explicitly instead — local +Y then stays horizontal, so roll is exactly zero:

```python
def look_at(eye, aim):
    d = (aim - eye).GetNormalized()
    yaw = math.atan2(d.y, d.x)                                  # heading in the XY plane
    pitch = -math.asin(max(-1.0, min(1.0, d.z)))                # +X tilts down under QuatFromAngleY
    return chrono.QuatFromAngleZ(yaw) * chrono.QuatFromAngleY(pitch)
```

**2. Check SELF-occlusion: the subject's own near-side structure can hide the action.**
The distance/FOV maths in the fast path only guarantees the subject *fits* the frame — not
that you can SEE it. A machine whose moving part sits inside a hull, frame, casing, or
between two side members is invisible from the natural side view because its own near-side
structure is in the way. (Real case: the FOSWEC's near hull float runs the platform's whole
length at 0.43 m tall, and reduced both yellow flaps — the entire subject of the video — to
slivers at the frame edges.) At the first-frame barrier, name the moving part and confirm you can actually see
it. The fix is a **cutaway**: stop drawing the near-side member. Visual shapes carry no mass
and no collision, so omitting one changes nothing in the physics — say so in a comment, and
record the cutaway in the plan so a later reader does not "repair" it as a modelling error.

**3. An opaque ground/water plane buries anything below it — use a translucent surface.**
`ChVisualMaterial.SetOpacity()` **is honoured by the OptiX sensor** (verified on 10.0). For
any partly-submerged or partly-buried subject this is the difference between a legible video
and a useless one: an opaque free surface hides the submerged span, while a half-width
"cutaway" sheet is worse still — seen nearly edge-on from a low camera it reads as a vertical
blue WALL behind the subject, and the VLM reports the device as "suspended in empty space
with no visible water". A translucent sheet gives the waterline AND what is under it:

```python
sheet = chrono.ChVisualShapeBox(14.0, 16.0, 0.02)               # full-width free surface at z=0
surf = chrono.ChVisualMaterial()
surf.SetDiffuseColor(chrono.ChColor(0.13, 0.44, 0.66))
surf.SetOpacity(0.32)                                           # OptiX honours this
sheet.AddMaterial(surf)
ground.AddVisualShape(sheet, chrono.ChFramed(chrono.ChVector3d(0, 0, 0)))
```

**4. A flat marking SUNK into its parent is inside an opaque solid — build it PROUD.**
A painted line, spot or joint offset *below* the face it decorates is not dimmed, it is gone: the
parent is opaque and the sensor draws its top face. A bowling lane put its board lines and pin
spots 2.5 mm under the parent's centre plane (top face 0.5 mm below the running surface) on the
reasoning that a proud marking could act as a contact step; the luminance profile along the lane
came back with a 2.12 range and **no periodic structure at all** — 13 board lines and 10 spots
rendered as nothing. That rationale also disappears once the running surface is a separate
collision slab (`skills/feature/contact/SKILL.md` → butted collision rows): a visual-only marking
has no physics consequence at any offset, so raise it clear of the face. A couple of millimetres
proud is enough and leaves no z-fighting.

**5. A support relation true in WORLD COORDINATES is not one the camera can see.**
A recurring defect in drop scenes: a body given a real, well-reasoned clearance from its support renders with *sky*
underneath it and reads as levitating: a cliff drop example's rock, held 0.050 m clear of the cliff lip
because the default 0.03 m envelope's pair sum exceeded the gap, showed 7-11 px of background
below its silhouette in 150 of 154 columns; a cup drop example's cup, placed 13.8 mm beyond the table
edge so it would not graze on the way down, had **zero** silhouette overlap with the table —
14 px of bare wall between them and ~470 px of uninterrupted background beneath. Both passed
the arrangement review as "clearance verified", which verified that the clearance was
*intended*, never that the result *looked* supported.

Gate it on the render buffer, and gate the right pixels:

- **Count the background pixels between subject and support at the subject's LOWEST
  silhouette column**, not across the whole silhouette. A round body against a straight edge
  necessarily shows background under its flanks, so a whole-silhouette count is unsatisfiable
  by construction — the cliff drop example measured 63 of 154 such columns even when correctly seated.
- **Overlap and under-fill are different cues, and the second is the one that reads as
  support.** When the camera sits *below* the support plane, material at support height that
  is farther away projects *lower*, so a far-side return can never produce silhouette overlap
  however far it extends — but it CAN land a band of support directly beneath the subject,
  which is what the eye is looking for.
- **Fix it by moving the SUPPORT's geometry, not the subject's position — after checking the
  dependency chain.** In both runs the subject's pose was *derived from* the support's, so
  moving the support propagates straight into the physics (the cliff drop example's `2H/g = 1.000000 s²`
  phase lock, the cup drop example's fall solve). Decouple the two first; both plans had to.
- **A gate satisfied by an occluder measured nothing.** The cup drop example's repair added three new
  gates and all three were satisfied by camera-side occlusion — the occluder was doing the
  work and none of the three actually sampled the region beneath the cup. Say which pixels
  each gate reads and confirm they are the pixels in question.

**6. Clear the sight line against every LARGE FIXED body, not just the subject.**
Defect 2 is the subject hiding itself; this is a third party standing in the way.
In a vehicle wave example the grazing camera sat on the far bank at `eye [62.0, -7.5, 1.6]`
aiming down a 90 m deck — and a bridge tower leg occupying `x [43.75, 46.25]`,
`y [-7.25, -4.75]` stood 15.75 m in front of it. The eye missed that box by
**0.25 m in y**, so a leg filled the centre third of the frame top-to-bottom and
the parapet line the camera existed to show was squeezed into the frame edge. A
pose can satisfy every distance/FOV/px-per-m check and still be blind.

Before rendering, test each camera eye and its sight line against the AABB of
every large fixed body (towers, walls, columns, gantries, containers). The cheap
fix is usually to move the eye PAST the obstruction rather than around it — here
`eye [41.0, -8.5, 4.0]` put the eye 2.75 m inside the span, which leaves both
towers, the anchorages and the abutment BEHIND the camera; going around instead
would have needed `|y| >= 11.75 m`, a 57 % distance penalty and an 11 deg bend off
the deck axis. When you move the eye, re-check the near-side clearance too: the
new sight line crossed the near parapet plane only 0.68 m above its top, which is
why that pose needs `z = 4.0` and not the original 1.6.

Not mechanically greppable — it needs each body's built pose and half-extents, so
no `lint_simulation.py` rule accompanies it. Make it a plan-side check instead: a
`## geometry_relations` line requiring every camera eye to be cleared against the
named fixed bodies, which is what the vehicle wave example added by amendment.

## Solve EVERY camera through the same rule — one literal pose is where the framing gate fails

When a plan commits camera poses, solve them all from the same framing rule
(`dist = span/(2*tan(fov/2)) * margin` at a stated elevation/azimuth) and let the script derive
the eye. A pose written as a literal alongside rule-solved siblings is the one that fails.

A loaded beam example burned a pre-run launch on exactly this: two cameras were re-solved through the rule
after a pre-flight found them too tight, the third kept its literal plan pose, and it alone tripped
the build-time framing assert at worst `|ndc| = 0.9617` against a `< 0.95` gate. Generalising the
eye solver to take `(aim, span, margin, elev, azim)` and running all three through it put every
camera at 0.836-0.899.

Two rules that follow:

- **Assert the framing budget at BUILD time, before any physics runs.** A cheap
  `assert worst_ndc < 0.95` over the scene's action points (deck ends, pier corners, the extremes
  of the expected motion) costs nothing and fails in a second; the same defect found at
  the first-frame barrier costs initialization/rendering, and after continuation costs
  the rest of the record plus VLM review.
- **Size the action points from the PEAK excursion, not the settled state.** The loaded beam example's
  "the tall specimen stays out of the small specimen's panel" check was computed against settled
  sag and held with only 1.7% margin once the real overshoot arrived — it survived by luck. Feed
  the gate the transient peak the contract predicts.

## Never place the gated camera ON the protagonist's travel axis

A camera whose view direction is parallel to the subject's horizontal travel foreshortens that
travel to nothing. Every size, legibility and framing check still passes — they measure the
subject, not its path — so this survives the arrangement gate and only surfaces at the VIDEO
verdict, after a full solve and render.

A paired fluid impact example lost an iteration to it. The prompt's verb was *thrown*; the plan committed the throw
as an initial condition (stones launched with 0.42 m of +y travel) and put the gated camera at
`(0, -2.15, 1.05)` looking along +y — the same axis. The arc projected 0.047 of half-frame
laterally, the clip read as two stones **dropped**, and the VLM independently used drop language
("initially suspended… both objects fall"). Moving the eye off-axis to `(-1.55, -1.85, 1.15)`
(screen-right ≈ `(0.766, -0.643, 0)`) lifted the lateral projection to 0.131 and the same motion
then read as a throw — ~124 px of lateral travel on a visible parabola.

So, when the prompt names a *directional* action (thrown, kicked, launched, rolled, swung,
pushed), preflight it as a projection, not just a size check:

- compute the screen-right unit vector for the pose and project the subject's full displacement
  onto it; a fraction of half-frame near zero means the action is invisible no matter how large
  the subject renders,
- prefer an oblique eye whose axis is well away from the travel direction, and
- check the mirrored alternative too — the paired fluid impact example declined the +x mirror because it shrank the
  *pebble's* own ring, which a separate objective depended on.

**Corollary — verify the legibility metric itself.** The paired fluid impact example's inherited W7 measured the
subject's *inscribed sphere* half-angle while the plan's bounds were authored against
`validate_plan_preflight.py::project_box` (an AABB-corner metric), a constant ~1.2x apart. On
the retired pose the error was invisible; on the new pose it would have printed a spurious FAIL.
Reimplement the checker's own metric rather than an approximation of it.

## A body-mounted camera INHERITS the mount body's rotation

`ChCameraSensor(body, rate, offset_pose, ...)` expresses `offset_pose` in the **mount body's
frame**, so a mount that is itself rotated rotates the camera with it. Mounting a review camera
on a tilted ramp tilted the horizon until the 12° slope rendered as a flat band.

Prefer a mount whose rotation is identity (the ground/floor body). When the mount must be a
rotated body, cancel its rotation explicitly:

```python
gq = mount.GetRot()                                     # the mount's world rotation
off_pos = gq.RotateBack(eye - mount.GetPos())           # world offset -> the mount's local frame
off_rot = gq.GetConjugate() * q_world                   # world aim -> the mount's local frame
offset_pose = chrono.ChFramed(off_pos, off_rot)
```

## EVERY delivered camera must still hold its subject at t_end

A witness table can go all-green while a delivered video ends on an empty room. a table-pushing test
passed W1-W9 and shipped a `sensor_detail.mp4` holding **zero** table
corners from t = 2.095 s to t = 3.000 s — the last 30 % of the clip and 100 % of the
plan's own still window — because the subject slid 3 m out of a static close-up.

That defect is invisible to physics witnesses and expensive in a way that is easy to
miss: a VLM judge shown that clip reported "launched out of frame", "flipped over",
"nothing for the last quarter" — **three consecutive false catastrophic reviews across
three iterations**, all traceable to this one framing fault, not to the model. The
benchmark's own judge is a VLM, so a clip that loses its subject scores as broken physics.

Rules:
- Gate it with a witness: at `t_end` AND at samples across the scored window, every
  DELIVERED camera contains its subject (wide: all body corners; a scoped close-up: its
  named feature points plus a stated minimum of the body's corners).
- A build-time framing assert must enumerate the poses the run REACHES, not the ones the
  plan PREDICTS, and for every delivered camera rather than just the wide one. a table-pushing test
  printed a comfortable worst |ndc| of 0.849 while the pose actually
  reached projected at 1.1499 and clipped the table for the whole final shot — its action
  box listed dy up to 2.32 m while the table rested at 3.0005 m. Iteration_005 then
  applied the fix to the wide camera only and shipped the empty detail clip.
- When a close-up cannot both hold a legible feature AND follow a large translation, the
  answer is usually a TRACKING rig, not a compromise field: keep a CONSTANT offset from
  the subject's measured position, which makes the feature's frame fraction invariant
  instead of decaying with distance.

## A tracking camera follows solved state — it is never parented to the protagonist

Attach a review camera to the body it is filming and it inherits that body's ROTATION
(see the body-mounted-camera section above), so the very tilt/rock the close-up exists to
show becomes invisible — the subject is stationary in frame while the world swings.

Do this instead: mount the sensor on a FIXED dummy rig and, after each
`DoStepDynamics`, call `SetOffsetPose` with an eye/target built from a constant offset
plus the body's already-solved position (`GetFrameRefToAbs()` on a `ChBodyAuxRef`, whose
`GetPos()` returns the COM, not the REF). This is review-only instrumentation: it READS
solved state and writes none, so it does not touch `motion_authority`.
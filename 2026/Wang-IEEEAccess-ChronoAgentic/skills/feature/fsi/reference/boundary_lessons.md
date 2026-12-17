# Boundary Lessons

Read the sections linked from the skill entry point when relevant to the scene.
Bare skill-relative paths below retain their meaning relative to the skill directory.

### Cylindrical BCE additions share ONE offset — every call must use the same `pos`

`ChFsiProblemCylindrical.AddCylindricalContainer(...)` appends marker-grid indices to one
`m_bce` set, then assigns the single global `m_offset_bce = pos`. A later call therefore moves
**all earlier cylindrical BCE markers**, not just the markers it added. This is explicit in
`ChFsiProblemSPH.cpp`, `ChFsiProblemCylindrical::AddCylindricalContainer` (the final assignment
after the bottom/side marker loops).

Multiple concentric floor/wall additions are legal only when every call uses the exact same
reference position as `Construct` and the primary container. Change radii, height, and side
flags to form an annulus or outer rim; never change `pos` to place a second floor at another Z.
A spill catcher added at `z=-0.005` moved an existing cup floor down 5 mm and let in-cup fluid
pin at that level before any spill. Moving only the second call's radii could not fix it because
the shared offset—not radial marker overlap—was the cause.

If a boundary truly needs an independent vertical frame, add it through an FSI rigid-body BCE
path or redesign the single cylindrical container. Do not stack differently positioned
`AddCylindricalContainer` calls.

### `AddRigidBodyMesh` is not a drop-in for `AddRigidBodyBox` — it may never finish

`AddRigidBodyMesh(body, frame, obj_file, interior_point, scale)` generates BCE by testing every
grid point in the mesh's bounding box for containment, so its cost is
`(bbox/spacing)³ × triangles`. A 1.1 m cone at 0.008 m spacing against 6500 triangles (1.1 M
points) produced nothing in four minutes; coarsening to 1500 triangles at 0.012 m did not rescue
it. There is no progress output, so it is indistinguishable from a hang.

For terrain, build the surface from **chord-fit `AddRigidBodyBox` slabs** — analytic and instant —
and pass the smooth profile to the renderer as `solid_kind="shell_mesh"` so the picture and the
physics are the same surface. Four or five slabs track a concave flank to a few millimetres.

### An ORIFICE must clear ~2 spacings of BCE bleed on EVERY side, or it is simply sealed

There is no "hole" API: `AddBoxContainer` and `Construct` take whole-side flags only, so any nozzle,
spout, slot or vent has to be composed from slabs left standing around a gap. **The gap you draw is
not the gap the fluid sees.** Each slab lays BCE markers that bleed roughly `num_bce_layers × spacing`
past its nominal faces, so two slabs flanking an opening each eat ~2 spacings of it from opposite
sides.

Measured on a fountain nozzle at `spacing = 0.015`, `num_bce_layers = 3`: a **0.060 m (4-spacing)
square bore was completely plugged** — a probe of the initialised BCE field found markers filling the
whole intended opening, and the tank ran watertight for a full second (head fell 0.006 m, 18 of
56,965 markers escaped, mean fluid speed decayed to 0.005 m/s). There is no NaN and no error: it
looks like a stable simulation of a sealed vessel, because that is what it is.

Rules of thumb, all verified on that scene:

- **Nominal bore ≥ 4·spacing + 2·(num_bce_layers·spacing).** Widening 0.060 → 0.120 m (8 spacings)
  bought ~4 usable spacings of channel and the flow started.
- **Probe the opening before you run it.** Build the geometry, `Initialize()`, then sample a grid
  over the opening's cross-section and count points further than `0.6·spacing` from every BCE
  marker. Report the *clear* fraction, never "are there markers in the bore" — the bounding box of
  found markers cannot distinguish a sealed hole from a working one, and will mislead you.
- **~4 usable spacings is open but NOT resolved.** That nozzle passed only 14 % of its ideal flow
  and produced a 1.0 m/s dribble against a Torricelli prediction of 3.47 m/s. Resolving an internal
  channel properly wants ~10 across it, and marker count goes as the cube: 2× resolution = 8× cost.

**Corollary — prefer a THIN-PLATE orifice to a composed duct.** A hole one wall-thickness deep in a
single wall is far better behaved than a tube built from slabs. On the same scene, replacing a
0.20 m composed duct with a thin-plate orifice took the velocity coefficient from **0.04 to 0.69**
(2.35 m/s sustained, steady to 3 % for a full second) and cut spurious ejections from 74.8 m/s to
21 m/s. A duct assembled from rotated slabs is also the classic overlap trap: its cheeks intersected
the wall pieces they passed through, and overlapping BCE is what ejected markers at **12× the
artificial sound speed**.

**Corollary — you cannot cheaply aim an SPH jet.** Both ways of turning a jet upward failed on that
scene: a tilted duct could not be resolved, and a deflector plate stripped **47 % of the speed and
72 % of the kinetic energy** (orifice 2.35 m/s → post-deflector 1.25 m/s), holding the crest to
0.67 m against a predicted 1.08 m apex. And a tilted *vessel* is not an option either — `Construct`
only creates axis-aligned fluid blocks, so a rotated tank cannot be filled. Plan jets along an axis,
or budget the resolution to resolve a real nozzle.

**Measure the jet at two stations.** A single velocity probe placed downstream of any obstacle
cannot tell you whether the orifice works — it samples water that has already interacted. Probe at
the mouth *and* mid-arc: if both read near `Cv·√(2gh)`, the stream is coherent; if only the mouth
does, whatever is downstream is the defect.

### A `Construct` box has a FLAT bottom; sloped ground does not

`Construct(box_size, pos, side_flags)` lays markers on a rectangular grid with
`pos = (centre_x, centre_y, BOTTOM_z)`. On a slope, setting `BOTTOM_z` from the terrain height at
the box's **centre** buries the uphill half inside the boundary's BCE shell. Embedded markers do
not flow: a release built that way sat at its source for four seconds and reported a front
speed of 0.0008 m/s — no NaN, no error, just a scene where nothing happens. Clear the **highest**
terrain the box spans, and let it fall the rest of the way.

### The VISUAL container and the PHYSICS container are separate — keep the visual one low

`fsi_surface_render`'s `tank_size` draws a pale reference box; the physics walls are the BCE
box from `AddBoxContainer`. Drawing the visual walls near the fluid's own height hides the
fluid behind them — a 0.30 m visual wall around a 0.35 m reservoir made the water nearly
invisible; 0.16 m read correctly. Size the visual box to just above the *settled* waterline,
not to the physics container.

## Boundary guards must latch a CROSSING, never test a POSITION

Same run, four separate mis-specified faces of one clause family, each costing an
iteration (004 rim, 005 floor, 006 count, 009 wall-occupancy). Every one aborted a
**healthy** solve, and each was proven spurious only by tracking marker identity through
the retained `frames/P_*.npy`.

- **The bug shape:** a clause infers an *event* ("fluid passed through a solid") from an
  *instantaneous position* ("is outside and below the rim"). Ballistic splash-over,
  contact compression of 0.3 mm, and debris drifting back under the pan all satisfy such a
  test without anything ever crossing a boundary.
- **Every gated clause needs BOTH a tolerance and a crossing latch**, and the latch must
  be on the tolerance surface, not the nominal one — fluid creeping at 0.4 m/s moves
  ~3.4 mm per frame and can never jump an 8 mm gap in one step, so a naive
  "was inside last frame" latch renders the clause permanently dead.
- **Count a de-duplicated union of markers**, not clause hits: one run aborted on
  "3 + 3 = 6" that was 4 unique markers against a threshold of 5.
- **Never define a residual by subtraction.** `n_floor_breach` sat frozen at 0 for 46
  frames while `n_through` grew to 108, because the non-breach count was defined as the
  remainder — so undetected transits were re-labelled "landed outside" by construction.
- Replay any rebuilt guard against every retained run and require zero aborts before
  spending a solve on it.

## `DepthPressurePropertiesCallback(zero_height)` takes an ELEVATION, not a depth

`p0 = density * gz * (zero_height - pos.z())` with `pos.z()` the **absolute world**
coordinate (`ChFsiProblemSPH.h:479`). So `zero_height` must be the charge's **free
surface** in world z. A reservoir *depth* placed there sits below the whole charge and
initialises every marker in tension with `rho0` under rest density — strictly worse than
omitting the callback. Cross-check by printing the resulting profile: zero at the top
marker, `rho*g*h` at the bottom.

## Predict cylindrical lattice counts with C++ rounding, and keep every size an integer of spacing

`ChFsiProblemCylindrical::Construct` sizes rings with **`std::round`** (half away from
zero); Python's `round` is half to even. A radius of exactly 12.5 spacings diverges: C++
builds 14 rings, Python predicts 13 — a silent **+17% marker count** that surfaced only at
a `== lattice` assert. Predict with `floor(x + 0.5)`, and **choose every `Construct` /
`AddCylindricalContainer` argument so its ratio to the spacing is an integer**, so no
reader's rounding convention can change the build. Positions are exempt — `pos` becomes
`m_offset_sph` verbatim and is never rounded.


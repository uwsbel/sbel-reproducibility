---
name: support-surfaces
description: >
  Deterministic codegen-time asset placement via the scene_layout.py helper:
  foot a child on a parent's real top surface (place_on, base_z) instead of
  guessing z, validate the layout (overlap with min-gap, door/passage clearance
  zones, robot-corridor reachability), and settle resting contacts with a native
  Chrono pre-roll before the loop. Read when the scene stacks/places objects on
  furniture, has doors/aisles to keep clear, or needs a robot to reach a goal —
  it turns the symbolic PLACE-ON/STACK-ON predicates from the former plan-stage `coordinates` rules (removed; not available)
  into concrete z and verified poses in simulation.py.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: planning
  tier: planning
  set: skills
---
# Skill: Support surfaces & placement validation

The deterministic, codegen-time complement to the former plan-stage `coordinates` rules (removed; not available). The
coordinates skill is symbolic (it composes `scene_predicates` into intended
poses); THIS skill executes that intent in `simulation.py` using the sanctioned
helper `scene_layout.py`, so "on top of" reads the parent's real surface and the
layout is checked, not eyeballed. It borrows the SceneSmith support-surface /
clearance / settle CONCEPTS (reimplemented natively in PyChrono — no Drake, no
LLM critic).

## Fast path

1. `import scene_layout as L` and `CAT = L.load_catalog(ASSET)`. Do not copy the
   helper into the iteration: the controller snapshots its exact bytes under
   `.runtime`, and ACCEPT ships it into `final/` when imported.
2. For an `indoor_populated` plan, initialize one literal
   `L.InventoryLedger({<semantic id>: <quantity>, ...})`. Call
   `inventory.record("<literal-id>", body)` immediately after each successful body
   creation (inside repeated-item loops), and `inventory.verify()` after all
   construction but before `sens.ChSensorManager(...)`. This is scored core and
   performs no physics step; `inventory.verify()` raises during RUN construction on any
   count that differs from the literal ledger.
3. Resolve every `PLACE-ON` / `STACK-ON` predicate with `place_on(parent_aabb)` →
   pass its `base_z` to `add_mesh`/`add_box`. NEVER hand-arithmetic the z of a
   child on a surface again.
4. Validate the built scene (richer than the inline INVALID-AABB print):
   `overlaps(aabbs, min_gap=0.06)`, `clearance_violations(aabbs, zones)`,
   `corridor_blocked(...)`. Print results into the body table.
5. **Enforce the density contract** (dense = maximal). After placing everything:
   - `L.floor_fill(floor_aabbs, floor_bounds, reserved_zones=ZONES, blocked_aabbs=WALL_BOXES,
     floor_area=<plan floor_area_m2>, fill_target=<plan floor_fill_target>,
     capacity_target=<plan capacity_use_target>, max_void_m2=<plan max_void_m2>)` —
     `floor_aabbs` are the bodies that STAND ON THE FLOOR only (furniture, appliances,
     floor props): never the slab, walls, doors, wall-hung decor, rugs/mats
     (`floor_covering`) or anything footed on another body — a mug on a table adds no
     floor (this is exactly what `land_fit`'s fill got wrong on
     phd_student_1b1b_apartment: 0.44 reported, 35% real). `reserved_zones` is the
     plan's itemized reserve (`current_contract.clearances` + zone table) as
     `[(name, x0, y0, x1, y1), ...]`; `blocked_aabbs` the shell wall boxes so the void
     scan cannot mistake a wall for empty floor. Verdicts: `sparse_floor` (fill or
     capacity use below target) → every committed floor row realized? then a batched
     PLAN amendment that commits more floor-standing items; `void_floor` → move or add
     a floor-standing body into the printed `void_rect` (plan amendment if nothing
     committed fits). Never grow a reserve to pass.
   - `L.land_fit(content_aabbs, (ground_sx, ground_sy), target=<plan land_fit_target>,
     fill_target=<plan land_fill_target>)` — the compactness check (`oversized_land` →
     spread placements or shrink the ground to `suggested_ground`); its `fill` is the
     legacy projected-content number, printed but not the density verdict indoors.
   - for each surface in the plan's `layout_density.major_surfaces` —
     `L.surface_occupancy(parent_usable_top, children_on_it, target=<plan occupancy target>)`
     with the parent tuple shrunk to the plan's `usable_area_m2` (top minus rim /
     basin / hob / backrest), never the raw furniture AABB. Track `children_on_it` as
     you place: every body whose `base_z` came from that parent's `place_on` (keep a
     `parent_name -> [child aabbs]` dict; with several instances of one surface asset,
     one line per INSTANCE; a STACK-ON layer above the bottom one is not a child of the
     top). `sparse_surface` → realize/reposition the props the plan budgeted for THAT
     surface, then amend the plan to budget more. Every reachable top of a
     floor-standing anchor/functional item is in `major_surfaces` (fridge, washer and
     cooker tops included) unless the plan's `bare_top_exempt` names it.
   Print the `DENSITY` lines (floor fill/capacity/void, land-fit ratio, one occupancy
   line per surface — format in `baseline/code_style/reference/print_templates.md`)
   into the body table — the one authoritative RUN and its reviews read them. Fix a
   failing verdict by its own metric; densify before you shrink. No empty floor patch
   above the void cap, no bare tops.
6. `settle(system, dynamic_bodies, duration=0.4, time_step=time_step)` right
   before the sensor/record loop — real physics, **scored core**. **REQUIRED for
   any scene with dynamic (`fixed=False`) props.** Then run the **post-settle
   stability check** (below) on the rest poses it returns.
7. Optional: `write_placement_csv(...)` — TABLE artifact, tag the call site
   `# review-only`.

## Core rules

### ground_z — foot outdoor props on the TRUE sampled terrain (CRG / heightmap)

For an outdoor scene on a sampled, non-flat ground (a CRG road/apron OBJ, an SCM heightmap), do NOT foot
laterally-offset props on a single reference z (route/centreline) — the ground rolls/tilts away and CRG
aprons are sunk a few cm, so props float or sink. Build a ground-height lookup once and foot each prop on
its own (x, y):

```python
gz = L.ground_z_fn(L.load_terrain_xyz(apron_obj))     # nearest-terrain-vertex z (numpy, no scipy)
add_prop("tree_%d" % i, key, (tx, ty), h, base_z=gz(tx, ty) - 0.2)   # roots buried 0.2 m on the real ground
```
For a large spanning structure on a grade (bridge / gate arch), `L.span_seat(gz, x, y, heading, depth)`
returns `(base_z, pitch)` from the ground at the footprint's up/down-track ends. (See `skills/feature/assets`
"Outdoor mesh props on sampled terrain" for the companion OptiX-scale-baking + mesh-trim rules.)

### place_on — foot a child on a parent surface

`add_mesh`/`add_box`/`add_cyl` take `base_z` (the child FOOT height; body center =
`base_z + h/2`). Default `base_z=0.0` = floor (unchanged old behavior). To put a
child ON a parent, read the parent's broadphase tuple right after you create it:

```python
add_mesh("table_1", "tableCoffee", (4.0, 7.0), 0.45, mass=14.0)   # parent
t_aabb = aabbs[-1]                                                 # its (name,cx,cy,cz,hx,hy,hz)
mx, my, mz = L.place_on(t_aabb, dx=0.10, dy=-0.05)                 # mz = table TOP z; dx/dy on-surface offset
add_mesh("mug_1", "mug", (mx, my), 0.10, mass=0.3, base_z=mz)      # mug foots on the table
```

- `PLACE-ON` → one `place_on` off the support's aabb.
- `STACK-ON` → chain it: each layer's `place_on` reads the aabb of the layer
  below (`aabbs[-1]`), so a 3-high stack is three `place_on` calls.
  **Multi-body SMC stacks need a 3–5 mm drop-in** (`base_z = mz + 0.004`): `place_on`
  returns the EXACT parent-top z, so every layer spawns in perfectly simultaneous
  contact — a 9-box exact-touch wall resonates and ejects itself during settle at
  `dt = 1e-3` (drifts of 100–2000 m; verified 2026-07-01). The drop-in OR `dt <= 5e-4`
  cures it; 2-body stacks (crate-on-pallet) are fine as-is. NOTE: the inflated-inertia
  bug (`feature/assets` real-mass HARD RULE) MASKS this instability by freezing
  rotation — after fixing inertia, re-verify every stack.
- Keep the child inside the parent footprint — `L.on_surface_ok(parent, child)`
  returns False if it overhangs.
- Support height = the parent AABB top (fast path; correct for box-like catalog
  furniture). For sub-AABB accuracy (recessed/legged tops) call
  `L.mesh_top_z(path, scale)` (uses trimesh; present in the `$CHRONO_PY` env), and
  fall back to the AABB top when it returns `None`.
- **Stacking on a CoACD-hull mesh (SAM3D-minted furniture)** — three rules that each
  cost a real iteration on upholstered furniture:
  (1) measure the support surface from the mesh's vertex Y-levels **at the child's
  actual XY strip**, not a center strip (the cushion at the pillow spots sat 12 mm
  higher than at center); (2) keep the child's full thickness clear of adjacent
  hull faces (a few mm of overlap with the backrest hull ejects a light prop at
  spawn — use ≥5 cm clearance); (3) a light prop (pillow-class, <1 kg) seeks its
  natural rest pose during settle regardless of spawn pose — an upright lean tends
  to slide (raise fabric friction ~0.9) or fall flat; either spawn it IN the
  measured rest pose or expect the stability report to flag the settle excursion
  even when the final rest is clean (judge the excursion via the CSV tail, not the
  drift number alone).

## Layout diagnostics API (`scene_layout.py`)

Six checks, all reading the `(name,cx,cy,cz,hx,hy,hz)` broadphase tuples you accumulate
as you place. Print their results into the body table — the authoritative RUN and its
first-frame/full reviews read them.

- `overlaps(aabbs, min_gap=0.06)` → list of too-close pairs. `min_gap=0`
  reproduces the old INVALID-AABB check; `0.06` enforces the contract's prop
  spacing. Fix overlaps by re-placing, then re-run.
- `clearance_violations(aabbs, zones)` where `zones=[("door", x0,y0,x1,y1), ...]`
  → bodies intruding a keep-clear rectangle (doors, aisles, robot lanes).
- `corridor_blocked(aabbs, start_xy, goal_xy, robot_width, bounds, cell=0.1)` →
  `True` if no `robot_width`-wide free path start→goal exists around the
  footprints. Use it when the prompt requires the robot to reach a target; a
  `True` means the layout traps the robot — open a lane and re-place.
- `floor_fill(floor_aabbs, floor_bounds, reserved_zones=(), blocked_aabbs=(),
  floor_area=None, fill_target=0.5, capacity_target=0.9, max_void_m2=0.6)` →
  `{fill, fill_target, capacity_use, capacity_target, reserved_m2, floor_m2,
  footprint_m2, void_m2, void_rect, max_void_m2, verdict}`. THE indoor density
  diagnostic: `fill` = Σ floor-standing footprints / net interior floor;
  `capacity_use` = the same / (floor − itemized reserve); `void_m2` = the largest
  empty rectangle left outside footprints, walls and reserved zones
  (`largest_void()` underneath — a 5 cm raster + maximal-rectangle scan).
  `sparse_floor` → realize the committed floor rows, then a batched plan
  amendment adding floor-standing items; `void_floor` → move/add a floor body
  into `void_rect`. Pass floor-standing bodies only — no slab/walls/doors/wall
  decor/rugs/tabletop props.
- `land_fit(content_aabbs, (ground_sx, ground_sy), margin=0.5, target=0.5,
  fill_target=0.2)` → `{fill, fill_target, ratio, ratio_target, content_extent,
  suggested_ground, verdict}`. The compactness diagnostic (prop/furniture aabbs
  only — never ground/walls). `ratio` = content envelope / ground area; below
  `target` → `"oversized_land"` → spread placements or shrink the ground/terrain
  to `suggested_ground` (margin already included). `fill` = Σ individual
  footprints / ground area — the legacy outdoor prop-fill, which double-counts
  props on carriers; indoors it is printed for continuity and `floor_fill` is the
  verdict that matters. `content_envelope(aabbs, margin)` gives the raw fit
  rectangle if you want to set the ground directly from the contents.
- `surface_occupancy(parent_usable_top, child_aabbs, target=0.70)` → `{occupancy,
  target, verdict}`. Per-surface density companion: children's XY footprint share
  of the parent's USABLE top (pass the parent tuple shrunk to the plan's
  `usable_area_m2`). Print one line per `layout_density.major_surfaces` entry;
  `verdict == "sparse_surface"` is first checked against that surface's committed
  semantic-inventory budget, then fixed by realizing/repositioning those exact props
  (never by floating props — every child sits via `place_on`), then by a plan
  amendment that budgets more.
## Scenario recipes → `reference/layout_recipes.md`

The rules above hold for every placed scene. Four layout *shapes* carry their own recipe:

| Your scene has… | Why it needs one |
|---|---|
| props nested in a bowl / crate / basket | CoACD works only for DEEP cavities; shallow and woven need a primitive open box |
| a densely populated tabletop | spawn-AABB margins ARE the stability budget (≥ 8–10 mm, square proxies) |
| chairs at a table | box proxies interpenetrate in the tuck-in zone and SMC shoves them out |
| a packed street wall | facade AABBs extend inward; corner slots clash; close the loop with an AABB sweep |

## Settling and stability

### settle — native Chrono pre-roll (REQUIRED, SCORED CORE, not review-only)

**Required for any scene with dynamic (`fixed=False`) props.** After building
bodies and BEFORE the sensor manager / record loop:
```python
spawn = {b.GetName(): {"pos": (b.GetPos().x, b.GetPos().y, b.GetPos().z),
                       "rot": (b.GetRot().e0, b.GetRot().e1, b.GetRot().e2, b.GetRot().e3)}
         for b in system.GetBodies() if not b.IsFixed()}   # capture BEFORE settle (stability_report shape)
rest = L.settle(system, [b for b in system.GetBodies() if not b.IsFixed()],
                duration=0.4, time_step=time_step)
```
It steps the existing system (already BULLET + contact materials) so resting
contacts resolve, returning `{name: {"pos": (x,y,z), "rot": (e0,e1,e2,e3)}}`. This
is real physics in the simulator the scene runs in — keep it in the scored core
(do NOT tag review-only, do NOT swap in an external solver). Skip it ONLY for a
pure jointed MBS with no free-resting contact (no dynamic props at all).

### Post-settle stability check (calibrated helper)

A prop that moves a lot during `settle()` was placed unstably (penetrating,
overhanging, or too tall/thin). Catch it here instead of in the record video.
Compare each dynamic body's rest pose (from `settle()`) to the spawn pose you
captured above with `L.stability_report` — its defaults (`drift_m=0.03`,
`tilt_deg=15.0`) are the calibrated thresholds `scene_layout.py` ships; they
replaced the old hand-rolled `(inferred — verify)` constants:

```python
report = L.stability_report(spawn, rest)          # calibrated: drift > 0.03 m or tilt > 15 deg
for name, r in report.items():                    # {name: {"drift", "tilt_deg", "unstable"}}
    if r["unstable"]:
        print(f"[UNSTABLE] {name}: drift={r['drift']*100:.1f}cm tilt={r['tilt_deg']:.1f}deg "
              f"-> re-place or pin fixed=True")
```

Reading the diagnostic: an `[UNSTABLE]` line means the spawn was not a stable
resting pose. Fix it at the source — re-place the body (correct `base_z` from
`place_on` / `mesh_top_z`, keep it inside the parent footprint) or pin it
`fixed=True` if it is a tall/thin/decorative prop the robot won't touch (see the
role-based table in `skills/feature/assets/SKILL.md`). A light prop's settle
EXCURSION can flag even when the final rest is clean — judge it via the CSV tail
(see the CoACD-stacking rules above). This is a printed diagnostic only — it is
real physics readback, scored core.

### Placement CSV (review-only)

`L.write_placement_csv("scene_placement.csv", records, overlap_status)` writes the
`scene_placement.csv` CLAUDE.md lists under Outputs. It is a table artifact, so its
single call site MUST be tagged `# review-only` (stripped at ACCEPT), exactly like
the matplotlib CSV mirror in `baseline/code_style`.

### Vehicle exception still holds

`place_on` treats the child as an axis-aligned box (foot = parent top). It does
NOT apply to wheeled catalog vehicles — codegen resolves `init_z` from tire
radius + chassis-frame offset (see the former plan-stage `coordinates` rules (removed; not available) → "Vehicle exception").
Use `place_on` only for rigid props/furniture/manipulands.

## Reference

- `reference/layout_recipes.md` — the four per-scenario layout recipes (containers &
  nesting, crowded surfaces, tuck-under furniture, urban street-wall packing).
- Helper source + tuple conventions: `$REPO_ROOT/scripts/assets/scene_layout.py`.
- Symbolic predicate derivation that feeds this: the former plan-stage `coordinates` rules (removed; not available) (PLACE-ON / STACK-ON).
- The `add_mesh`/`add_box` `base_z` consumer contract (the "DETERMINISTIC PLACEMENT"
  conventions): `skills/feature/assets/reference/add_mesh_contract.md`.

## A mesh's AABB top is not its support plateau — measure the plateau

`place_on` foots a prop on the carrier's declared top. For a mesh whose tallest feature is not
its usable surface, that is the wrong plane and every prop on it spawns in mid-air.

`modern_minimalist_bedroom` iteration_000: the bed mesh's AABB top is its **headboard**. Scanning
the OBJ, footprint coverage collapses from 85% to 8.3% between native y 0.210 and 0.230 — the
mattress plateau is at 0.682 of the mesh height, so every bed prop was footed **0.21 m above the
mattress**. The pillows and cushions dropped that distance and landed on their sides, which reads
as a physics failure and is actually a support-height declaration error.

For any carrier with a headboard, backrest, lip, rail or raised edge: scan the mesh for the
z at which footprint coverage drops off, declare that plateau as its own entry in the plan's
`reference_heights`, and foot the props on THAT name — not on the mesh height. State the rule
next to the value so codegen cannot silently revert to the AABB top.

## `add_mesh` scales ONCE — footprint is a consequence of height, never an independent choice

`add_mesh` scales a mesh uniformly by `height/ny`, so its plan-view footprint is fixed at
`nx*nz*(height/ny)**2`. A plan that declares a height AND an intended footprint has declared
two things that cannot both be true, and `surface_occupancy` will disagree with the plan the
moment it measures the realized body.

The same run declared a bed at height 0.45 with a 2.80 m2 footprint; the catalog aspect
realizes **1.33 m2**, and bed occupancy measured 0.136 against a 0.35 target. Pillow, cushion,
throw, rug and shelf were all wrong the same way. The fix that held was to re-derive every
height from the catalog aspect for the footprint the layout actually needs (bed 0.45 -> 0.65,
realizing 2.775 m2) and to compute every `footprint_m2_each` and `usable_area_m2` AS
`nx*nz*(h/ny)**2` — the realized value, not an intended rectangle. After that the plan and
`scene_layout.surface_occupancy` cannot disagree.

Corollary: a flat/wide asset cannot be made to fit by choosing a height alone. If no legal
height satisfies both the footprint and the headroom, the asset is wrong for the slot — say so
as a plan defect rather than shipping a number that will be contradicted at measure time.

## Rocking a STACK is not rocking a block

Housner's rigid-block rocking arithmetic — the energy retention `r^2` per impact, the
peak recursion, the decay time — is derived for **one** rigid body striking a rigid
plane. A stack of `N` bodies is not that body. Every internal interface dissipates at
the same impact, so the retention a plan may safely assume falls far below the
monolithic value.

A driven stack example planned a 12-book column with the monolithic `r^2 = 0.577` and committed
`>= 4 reversals` decaying over `1.9 s`. Measured on the authoritative run: retention
**0.225** (2.6x lower), **one** clear swing (`-3.500 -> +1.628 deg`), quiet by
**0.657 s**. Fed back into the *unchanged* recursion, 0.225 reproduces the measurement
— the recursion was never the defect, one constant was.

Rules:
- Never carry a monolithic retention into a multi-body stack. Treat `r^2` as unknown
  and either measure it from a first run or bound the witness so it cannot fail by
  construction.
- **An undriven stack settles in well under a second.** Two independent builds agree:
  this one at 0.657 s, and a back-catalogue stack at 0.4 s with 0 reversals. A plan
  promising a "handful of rocks" from a passive release is promising something the
  physics does not do — say so at PLAN time, before a user accepts it.
- Sustained teetering needs a driver. A motorized shaking base is a legitimate,
  physically-strict one and stays in pure rigid-body MBS (`feature/joints` →
  "Driven bases"); a solved fluid medium is NOT the only option, and claiming it is
  pushes a scenario into a needlessly heavy build.
- Peak-to-peak angle growth across a rocking step is not automatically an energy-gain
  bug: asymmetric pivots (`alpha_front != alpha_rear`) buy more angle on the shallow
  side for the same energy. Check the CoM lift, which must be monotone; do not "fix" a
  recursion that is correct.

## Sweep EVERY prop against its carrier's realized edge — the failure margin is millimetres

`prop_overhangs: 0` is a bound you either meet or burn a run on, and the violations
arrive at a scale no eyeballed layout catches.

**The sweep is a script, run at PLAN time (2026-09-07):** `python3
scripts/validation/validate_plan_layout.py <plan>` reads the plan's literal placements, the
catalog and `layout_density.support_planes` and reports, in one pass, every class the
runs below discovered one at a time — `cell_mismatch`, `aabb_overlap`, `prop_gap`,
`overhang` (against the `band` when declared), `plane`, `bare_tier`, `sparse_tier`,
`usable_overclaim`, `wall_intrusion`, `floor_fill`. `plan_check.py` will not
publish a plan it rejects. And the lanes themselves are SOLVED, not typed:
`python3 scripts/assets/solve_layout.py <plan>` packs every `on:` row onto its carrier's
declared planes (owned lanes, tallest at the back, `prop_gap_m` / `edge_margin_m`,
each instance's own variant cell) into `layout.json` in one call — the arithmetic
that cost the craft plan ~100 heredoc turns and three amendments. The two rules below
are what the scripts implement; you still author the planes and bands they work
against, and CODEGEN still sweeps the collision shapes it actually hands Bullet (next
section) because those are not in the plan.

`mid_century_modern_family_home` failed its numeric physics review on **one prop
overhanging by 1.3 mm** (`credenza_tray`, tray edge 2.3904 vs top edge 2.3891). The
expensive part was not that defect — it was that the plan-side sweep prompted by it
immediately found two more the executed run had not flagged: a sofa throw **flush at
the seat-span edge, margin -0.00003 m**, and a duvet with 6.2 mm. Both were invisible
to the run because the script tested props against the carrier's booked AABB, while
the real limit was a narrower band inside it.

Two rules follow:

- **Sweep all props at once, from the plan's own literals** (footprint x catalog aspect,
  at each row's yaw and group pitch), and re-run the sweep *after* every edit rather
  than reasoning about rows independently. The flush-throw case only appeared once the
  z-raise and the x-shift had both been applied.
- **Test against the functional band, not the cell.** A sofa's clear seat span excludes
  the backrest, a bed's mattress plateau stops short of the headboard face (30 mm, on
  the catalog bed), a bookshelf's tier boards are narrower than the carcass — and shelf
  props are keyed by tier, so a `parent_of` sweep never reaches them at all. Declare
  each band and test the union of cell and band.

Fix at the cause, not at the row: moving only the offending prop trades one violation
for another (here it would have cut the tray-to-basket gap from 0.040 to 0.030 m).
Shift the whole prop row and preserve the pitch.

## Audit the shapes you hand Bullet, not the cells you planned (craft_supply_hoarder_bungalow)

A spawn audit that tests plan cells against each other verifies the PLAN, not the
SCENE. It cannot see the one thing that actually ejects props: geometry inside the
carrier that no cell describes.

That run passed its own cell audit, spawned clean, and then failed numeric physics on
90 of 244 bodies over the drift bound, prop drift 0.2679 m against 0.02. The
discriminator was exact and worth remembering, because it names the failing class in
one line: **every carrier built with a COMPOUND collision proxy ejected its props (up
to 2.08 m); every carrier built with a SOLID BOX proxy settled fine.** `shelf_proxy`
inset its side and back panels 0.03 m into the cell and `cart_proxy` its four posts
0.04 m, while the lane solve placed props to a 0.01 m margin — so every edge prop
spawned ~0.02 m INSIDE a panel. Separately the tier boards hung below their plane, so
a 0.35 m basket on a 0.36 m pitch penetrated the board above by 0.024 m.

Rebuilt as a sweep over **every collision box actually handed to Bullet** — all 304
shapes in world coordinates, pair against pair, reporting penetration DEPTH, with only
family-masked pairs excluded — the same audit returned **63 penetrating pairs on the
failed build and 0 after the repair**, and it found what no cell check could: two rugs
running under four slab-footed bodies whose bottoms sat 11 mm inside a 12 mm rug.

Rules:

- **The audit runs on the real collision geometry and is a BUILD STOP.** Cheap, offline,
  before any solve. On the next two rounds it caught 6 curtain-vs-furniture
  interpenetrations and then a 9-of-9 mint-cell mismatch, each before a run was spent.
- **A support proxy carries support surfaces only** — a bottom plate plus one full-cell
  board per declared tier, board thickness well under the tightest headroom (0.005 m
  against a 0.006 m gap, ~10x the collision margin). Carcass panels, posts and backs
  are render geometry; giving them collision is what puts a panel where a prop goes.
- **Rigid contact cannot express a compressed textile.** A 10-12 mm rug under a
  slab-footed body is a permanent interpenetration, not a settle transient: derive
  those pairs FROM THE SWEEP and mask them into a collision family. Do not hardcode
  the list, and do not thicken the rug to dodge it.

## A declared prop plane that is not the realized mesh top sinks every prop on it

The corollary to the plateau rule above: once you have measured the plateau, the
declared plane must **be** it. In the same run all eleven flat-topped carriers had prop
planes 0.020 m below their realized mesh tops, so 23 props footed ~18 mm *inside* the
visible tabletop. Physics never complained — contact was clean against the plan-owned
proxy — so it survived a numeric review and would have shipped as a visible artifact.
Only a review that compares the declared plane to the realized mesh top catches it.

Do not "correct" a plane that is deliberately functional rather than geometric: a seat
sits below its backrest, tier boards sit inside the carcass, a mattress plateau sits
below the headboard. Record that distinction next to the values (`prop_planes.note`),
or the next repair pass will flatten them all to the AABB top.

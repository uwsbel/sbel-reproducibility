# support_surfaces — per-scenario layout recipes

Part of the support_surfaces skill. `SKILL.md` carries the rules that hold for **every** placed
scene (`ground_z`, `place_on`, `settle`, the stability check, the diagnostics API). The recipes
here each apply to **one shape of layout**. Read the one your scene matches.

| Your scene has… | Read |
|---|---|
| props nested inside a bowl, crate, basket, tray | §1 collision, §2 placement |
| a densely populated tabletop / worktop | §3 |
| chairs at a table, or any tuck-under furniture | §4 |
| buildings packed along a street with sidewalk props | §5 |

---

## 1. Containment collision — CoACD for DEEP containers, primitive open-box for shallow

A minted container mesh plus its `<key>_coacd.json` hulls gives genuine concave containment
**only when the cavity is deep**. An open produce crate (cavity ≈96 % of its height, 24 hulls)
held its contents perfectly. A wide, SHALLOW bowl (cavity ≈86 % but only ~0.095 m deep) FAILED:
CoACD's convex hulls intrude into the tiny cavity, so contents spawn overlapping collision
geometry and are ejected (contents drifted 0.5–2.5 m).

- **Deep container** (crate, bin, tall basket) → mint + `decompose_assets.py` (CoACD), use the
  sidecar hulls. Works.
- **Wide / shallow container** (bowl, tray, dish) → keep the minted mesh as the VISUAL but give
  it a **PRIMITIVE open-box collision** (floor slab + 4 thin walls sized to the interior,
  `floor_off` aligned to the visual cavity floor, ~14–16 % of height). Robust — the open-box
  collision that always works, under a rich minted skin.
- **THIN-WALLED woven / wicker containers → open-box regardless of depth.** CoACD on a woven
  basket hits the 128-hull cap with the concavity threshold still exceeded; the hulls fill the
  cavity and bulge past the underside, so contents AND the basket eject at spawn. Only
  rigid-walled deep containers decompose usefully.

Check cavity depth before trusting CoACD: sample the mesh's top-Y at the centre vs the rim (a
real cavity has centre-top ≪ rim-top); under ~0.12 m absolute depth, prefer the open box.

**Size the interior from the contents, single layer.** N contents must fit the open-box interior
in ONE layer with ≥ 1.5 cm wall clearance and ≥ 1 full diameter centre-to-centre. If they do not
fit, ENLARGE the container height (footprint scales with it) rather than stacking. A stacked
spawn pyramid never comes to rest: the contents keep tumbling after settle, and tens of thousands
of steps later a content-wall wedge fires the whole container across the room — a LATE blowup
invisible to the settle gate. Catch it in the record CSV, not the stability table.

## 2. Containment placement — nesting small props INSIDE a container

For genuine physical containment, build (or collide) the container as an open box — thin floor
slab + four thin walls, open top, via multiple `ChCollisionShapeBox` on a single `ChBody`.
Contents then nest against real walls. A box-PROXY container mesh is a SOLID box: a prop "in" it
rests on the proxy TOP, never inside.

Two rules that each cost an iteration:

1. **Foot contents on the container's interior floor** (`base_z = container_base_z +
   floor_thickness`), and keep every item's XY clear of the walls by its own half-extent
   (`|offset| + radius < interior_half`). An item at `y=±0.10` in a `±0.11` interior with
   `r=0.035` spawns INTO the wall and is ejected. Size the container to the contents, not the
   reverse.
2. **Stagger the drop-in** a few mm per item (`base_z += 0.002·i`) so a pile never spawns in
   simultaneous exact-touch contact (the same SMC resonance rule as STACK-ON), and make the
   container heavy enough (low CoM) that the settling contents do not shove it.

Nested-content scenes need a longer pre-roll: **settle 0.8 s** (0.4 s leaves contents tumbling).

## 3. Crowded-surface spawn clearances

On a densely populated surface, spawn-AABB margins ARE the stability budget — SMC turns tiny
overlaps into ejection kicks (`F ≈ k·δ`: at YoungModulus 2e5, a 1 mm overlap on a 0.1 kg prop is
≈200 N → hundreds of m/s; victims tunnel through walls and leave the world).

- **≥ 8–10 mm gap between every box-proxy pair**, computed from MEASURED footprints (catalog
  `nx,nz` × `height/ny`), never from budgeted guesses — a minted plate at h 0.03 was 0.37 m wide.
- **Box proxies are SQUARE.** "The round plate physically clears the round mug" is invalid — the
  corners collide. Prefer smaller real-world heights for flatware (side plates 0.016–0.022) over
  optimistic packing.
- **Two mirrored overlaps are not equally safe**: a 7.5 mm overlap resolved gently while the
  mirrored 13.5 mm one ejected three bodies — depth is nonlinear (`F ∝ δ^1.5`). Treat ANY spawn
  overlap as a defect even if one run survives it.
- If a surface cannot host an item at these margins, MOVE the item to a roomier surface and note
  the deviation in the plan.
- Not mechanically lintable (it needs catalog-scaled footprint arithmetic); the codegen-time
  guard is running `L.overlaps` over the SAME-surface item set with `min_gap=0.008` before
  committing the layout.

## 4. Box-proxy furniture cannot tuck under other box-proxy furniture

A chair's full-AABB box proxy and a table's box proxy INTERPENETRATE in the tuck-in zone (the
real chair seat slides under the tabletop; the proxies collide), so SMC pushes the chairs out
~5 cm during settle. The excursion is benign and fully damped (settle ratio ~0.04) but it flags
`[UNSTABLE]` on drift and slides the chairs visibly.

Either seat the chairs just clear of the table's AABB footprint (no proxy overlap), or give the
chair a seat+legs+back compound proxy. Judge the flag via the CSV tail + VLM, not drift alone.

## 5. Dense street-wall / urban packing

Packing buildings shoulder-to-shoulder along block edges and dressing the sidewalk:

- **A facade AABB extends INWARD from the face line.** Sidewalk props belong in the band BETWEEN
  the face line and the curb, never behind the face — props placed "at the facade" minus a margin
  landed INSIDE the buildings (109 spawn overlaps in one layout).
- **Corner slots clash with the adjacent edge's building flanks.** Leave the last ~6 m of each
  edge propless, and register core towers into the block's AABB set BEFORE packing its walls.
- **Wide props (dumpsters, shelters, racks) must be face-aligned with the LONG axis along the
  facade** (rotate +90 if the mesh's long axis is its depth); random yaw swings their long axis
  into the facade.
- **Close the loop mechanically.** After generation, run one yaw-aware AABB sweep over ALL bodies
  (gap ~0.1) and drop/nudge survivors — three rounds of hand slot-tuning still left edge cases
  that the sweep caught deterministically.

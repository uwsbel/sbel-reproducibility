---
name: asset-discovery
description: Apply the universal per-entity asset decision policy, then resolve catalog/SAM3D assets before placement. Use for every fresh or migrated plan; demo family and legacy asset tiers never select a different path.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: planning
  tier: planning
  set: skills
---
# Skill: Asset Discovery Protocol

## Fast path

Apply `AGENTS.md` → "Request scope and rule ownership" first. A catalog-only or
no-new-assets request excludes minting; resolve the inventory from allowed inputs.

1. **Classify every entity through one policy.** Read
   `reference/asset_resolution.md` and `contracts/asset_policy.json`. The decision ladder is
   prompt-family neutral; ignore demo identity and legacy `asset_tier` metadata.
2. **Discover (in order):** (a) the materialized project catalog, (b) Chrono
   built-in data (`sensor/offroad`, `models`, etc.), (c) `data/scene/assets.json`
   metadata if present. See `reference/api.md` for the source catalog + paths.
3. **Separate physics from appearance.** An analytic collision proxy does not
   license a semantic prop to use a primitive visual. Record both choices in the
   mandatory `## asset_resolution` table. Decompose articulated assemblies before
   choosing appearance: resolve recognizable rigid components separately, bind
   their visuals to their solved bodies, and keep joints/loads independent of
   visual meshes. Use the component rules in `reference/asset_resolution.md`.
4. **Close topology:** every requested object lands in `assets[]` OR
   `scene_objects[]`, and every declared name has one asset-resolution row.
5. **Size every mesh asset:** assign each a real-world height in the plan's
   `## asset_dimensions` scaling list, by category-as-ground-truth against
   `reference/reference_dims.md`, then run its relative-consistency self-check.
   The catalog `{nx,ny,nz}` are non-metric — never size off the mesh. (This is the
   design-agent sizing step; it fixes the "chair bigger than the table" defect.)
6. **Order implementation_steps:** static scene first (supports before supported),
   moving/actuated bodies LAST.
7. **Validate and prepare:** PLAN runs `plan_check.py --inspect`; after
   approval CODE binds assets with `prepare_assets.py --reuse` before CODEGEN.

Filenames, path conventions, and the inline mesh-load API are in `reference/api.md`.

## Mesh acquisition and measurement

**Getting a prop's mesh — SAM3D minting is the DEFAULT.** Each distinctive scene prop
is MINTED as a real textured mesh with SAM3D (`gen_asset.py`, offline/GPU — see
"Minting a scene asset" below), which appends a `{path, nx, ny, nz}` row to
`assets/mesh_catalog.json` that the `add_mesh` helper consumes unchanged (see
`skills/feature/assets/reference/add_mesh_contract.md`). **Reuse an existing catalog
row only when one already covers the object** (same noun, right proportions) — the
catalog is the registry of already-minted assets, not a fixed kit to shop from. Loading
from it is the runtime path; deciding what enters it is minting-first. **Availability fallback:** if the SAM3D stack is unavailable (no GPU / no `vendor/sam3d`
/ no `OPENAI_API_KEY`), use the closest existing catalog row, or a primitive if none
fits, provided it preserves the committed recognition cues; otherwise report the
unresolved visual requirement. Minting is never a runtime dependency and `simulation.py` never imports the
generator. Never invent a `mesh_catalog.json` key that does not exist.

**Mint and MEASURE before the layout — the plan role does it, in one batch
(craft_supply_hoarder_bungalow, 2026-09-07).** The old order was PLAN → approve →
ASSET_PREP mints → CODEGEN measures; so every minted key entered the plan as an
ESTIMATED cell, CODEGEN's mesh-sizing audit hard-stopped on the delivered mesh, and the
whole layout went back to PLAN — twice in one run, ~40 min each, no physics executed.
Minting nine meshes took five minutes. The order is now: draft `## assets`,
`## asset_dimensions`, `## asset_resolution` → `python3 scripts/assets/premint_assets.py
history/<run>/plan.md` (mints every sam3d row into `assets/generated/<run>/`, retries,
prints each key's realized yaw-0 cell at your height) → solve the layout from those
measured cells. `plan_check.py` refuses a plan that scales a sam3d key that is
not on disk; a key that will not mint is switched to its declared fallback BEFORE the
layout, with the fallback's measured cell. Post-approval `prepare_assets.py` only binds
the manifest (it launches the GPU pipeline solely for a key still missing).

**Discover keys through `python3 scripts/assets/catalog_view.py --grep <noun>`, never by
reading `mesh_catalog.json`.** The shared catalog outlived its files: 614 rows, 130
meshes on disk (the `generated/` kit alone: 474 rows, 100 files). Naming a dead row
fails the asset gate and re-maps your whole bill of materials — the craft run's first
draft did exactly that. `catalog_view.py --check keyA,keyB` confirms a shortlist;
`--height H` prints the realized cell.

## When This Applies

- **Every prompt and every fresh or migrated plan.** The plan always carries
  `## asset_resolution`; an entity-free plan records `entities: []`.
- Primitive-only plans may still have an empty `assets[]`, but their visible
  `scene_objects[]` each receive a row proving why the primitive path is legal.
- Prompt folders and benchmark metadata may describe content; they never bypass or
  replace this decision policy.

Do not confuse external assets with procedural primitives: simple geometry,
generated boundaries, and terrain patches belong in `scene_objects[]`, not
`assets[]`.

## Asset Discovery Protocol (in order)

1. Search project assets under `data/scene/` for `*.obj` files and inspect
   the directory structure.
2. Search Chrono built-in assets (for outdoor props, basic shapes, etc.)
   under the Chrono data directory, e.g. `sensor/offroad`.
3. Inspect metadata (if present): read `data/scene/assets.json` for project
   asset metadata.

(Asset-source catalog and path conventions: `reference/api.md`.)

Before binding catalog rows, classify each user-mentioned object with the canonical
ladder in `reference/asset_resolution.md`. The older construction-source categories
still determine which plan list owns the object:

- `wrapper_or_vehicle_json` / `imported_mesh_asset`: use this asset discovery
  protocol and put the result in `plan.assets[]`.
- `procedural_primitive`: simple rigid geometry that can be described by basic
  dimensions and material properties. Put it in `scene_objects[]` with
  dimensions and physical parameters.
- `generated_boundary`: containers, walls/floors, and terrain patches. Put it in
  `scene_objects[]`.

If no exact catalog match exists for a recognizable rigid object, choose SAM3D in
the plan. A primitive is its declared availability fallback, not a competing PLAN
choice. Canonical geometric shapes and generated boundaries remain primitives.

## Minting a scene asset (SAM3D — the default asset path)

SAM3D minting is the DEFAULT way a distinctive scene prop gets its mesh (e.g.
"pallet jack", "forklift cage", "industrial spool", a sofa, a dining table): generate
a real textured mesh rather than reaching for a fixed kit or settling for a primitive
box. Reuse an existing catalog row only when one already covers the object. Minting is
an OFFLINE asset-prep step run in the `chrono-agentic` conda env (torch + SAM3D deps —
NOT `$CHRONO_PY`, the PyChrono env, which has no torch), never inside `simulation.py`:

```bash
conda run -n chrono-agentic python $REPO_ROOT/scripts/assets/gen_asset.py \
    --prompt "industrial orange pallet jack" --key palletJack
# -> writes assets/generated/palletJack.obj (+ .mtl + texture)
#    and appends {"palletJack": {path, nx, ny, nz}} to assets/mesh_catalog.json
```

Then place it exactly like any catalog mesh — but its real-world height comes from
the `## asset_dimensions` scaling list (category-as-ground-truth via
`reference/reference_dims.md`), NOT from the printed `ny`. The catalog `ny` of a
generated mesh is the SAM3D-normalized extent (non-metric), so size it by category
like any other asset: `add_mesh("jack_1", "palletJack", (x, y), height=<from asset_dimensions>, mass=...)`.
Rules:

- **Gated / graceful fallback — resolved at PLAN time.** `gen_asset.py` runs in the
  minting env recorded by `setup_sam3d.py` (`.runtime/sam3d.json`, historically
  `chrono-agentic`) and needs the SAM3D checkpoints + `OPENAI_API_KEY`; the plan
  role reaches it only through `premint_assets.py`. PLAN declares a real fallback; when
  the premint reports a key `failed`, the plan switches that row to the fallback and
  commits the fallback's measured cell. ASSET_PREP selects a fallback itself only for a
  key that vanished between approval and prep, and records the reason in the manifest.
- **Triage the MESH, not the product image (ros_city_drive, 2026-07-27).** A beautiful
  2D product image can still mint a garbage mesh: a wide townhouse-row photo became a
  giant lying CYLINDER; "ribbon windows" became a featureless gray slat box. Flag
  suspects mechanically from the catalog row — a building whose `nz/ny`-derived depth
  approaches its width (cubic/deep) is suspect — then render a MUGSHOT lineup (one
  camera stepped building-to-building; per-index frames give deterministic labels)
  and eyeball each before instancing it across a scene. Re-mint failures with
  shape-safe prompt hints ("flat front facade, shallow rectangular building block,
  architectural model").
- **One noun → one key, OR a variant cycle for repeated props.** A row repeated a few
  times reuses one key across instances (`jack_1`, `jack_2`). A row repeated MANY times
  (`variation: varied|assorted` — the former plan-stage `semantic_inventory` rules (removed; not available) → "Variety is a plan
  decision") declares `build_ref: keyA/keyB/keyC`: one `## assets` entry and one
  `## asset_resolution` row per variant, minted as ONE premint batch with prompts that
  differ in colour / print / fill state / wear but keep the silhouette class ("ball of
  teal wool yarn", "ball of mustard wool yarn"…). Instance `i` is built from
  `refs[i % k]`. The validator requires `min(5, 2 + quantity // 10)` variants for
  `varied` and `min(6, 3 + quantity // 10)` for `assorted`; 57 identical yarn balls
  from one mesh read as a shop display, not a hoard.
- **Catalog is the single integration point.** A generated mesh is indistinguishable
  from a catalog mesh to `add_mesh` once its `{path, nx, ny, nz}` row exists (Y-up,
  `ny`=height). Collision is still the auto-scaled box proxy `add_mesh` builds.
- Generated meshes count as `imported_mesh_asset` → list in `plan.assets[]`.
- Helper: `$REPO_ROOT/scripts/assets/gen_asset.py` (`--help` for flags:
  `--kit`, `--up`, `--image`, `--force`).

## Contextual props (resolve the plan-owned semantic inventory)

Anchor objects imply the small props that make a scene read as "in use": a
ping-pong table implies paddles + a ball; a desk implies a monitor + keyboard;
a workshop bench implies tools; a dining table implies plates. For populated
indoor scenes, the former plan-stage `semantic_inventory` rules (removed; not available) owns that inference and commits the
exact quantities, activities, layers, supports, and capacity arithmetic before
this skill resolves meshes. Do not independently add a second asset proposal pass.

- **Scope gate (HARD):** infer contextual props only for populated scene/interior
  generation. A single-mechanism benchmark that merely mentions a room records
  `semantic_inventory.scope: not_applicable`; do not pad it. This excludes indoor
  density quotas, not a setting explicitly requested by the user. Represent a
  named setting with the minimum recognizable context committed in the visual
  requirements; resolve those entities through the same asset policy.
- **Quantity seed, not a quota:** 2–5 props per ordinary named anchor and roughly
  one prop per 0.15–0.25 m² of support top are useful candidate-generation priors.
  Capacity arithmetic and activity/layer coverage decide the committed count.
  Medium props (trays, cutting boards, filled baskets, bowls with contents, small
  appliances) should carry large surfaces; repeated cutlery is not semantic
  diversity.
- **No bare tops, no empty floor:** every reachable top of a floor-standing
  anchor/functional item is in `layout_density.major_surfaces`, appears in the
  semantic inventory support-budget table and reaches its target (≥ 0.70 of the
  usable top); every zone's furnishable floor is ≥ 90% used by floor-standing rows.
  The user approves the exact inventory, including rows with `priority: contextual`,
  in the single plan pause.
- **No open-ended post-run reservoir:** a density or placement failure does not
  trigger a critic to invent another 5–8 objects. If the hash-bound first frame or
  runtime DENSITY lines contradict the plan-time arithmetic, repair the cause or
  batch ONE plan amendment that adds/substitutes/repositions inventory to the
  metric that failed and recomputes its exact totals.
- **Selection ladder (same as any object):** closest catalog key → mint with
  SAM3D if distinctive and no close key → primitive fallback.
  Record the resolved key in `semantic_inventory.build_ref` and a real fallback in
  its `fallback` cell. Never invent a new key for a prop the catalog already covers.
- **Physics discipline unchanged:** contextual props follow the role-based
  fixed/dynamic rule, sit ON their support via `place_on` (never float), get
  `## asset_dimensions` heights like every mesh, and count in the land-fit +
  surface-occupancy diagnostics. If a contextual prop would crowd a robot path
  or maneuver zone, relocate it to a surface first, drop it only if no surface
  can take it — clearance still beats richness.

## Topology Closure Rule

Asset discovery is only one part of planning. Before submitting a plan, compare
the concrete physical objects in the user request against the union of
`plan.assets[]` and `plan.scene_objects[]`. Every requested object must be
represented in one of those two places.

Use construction-source categories rather than scenario-specific examples:

- simple rigid geometry goes in `scene_objects[]` as `procedural_primitive`
- generated supports, enclosures, boundaries, and terrain patches go in
  `scene_objects[]` as `generated_boundary`
- built-in robots (Viper / Curiosity / TurtleBot), wrapper vehicles, and complex
  props with available loaders or mesh files go in `assets[]`

Do not submit a plan where only the actuated/moving entity is present while the
supporting topology named by the user is missing.

## Validation Rules

- Skipping required asset discovery: plan WILL BE REJECTED.
- Writing "No specific asset files found" or "assume generic assets" for an
  object that truly needs an external asset: REJECTED.
- Listing a path that was never returned by asset discovery (i.e. invented): REJECTED.
- Include requested assets and context necessary to express the requested setting,
  committed in the visual requirements, or the populated indoor inventory. Do not
  add unrelated decoration or treat a prop count as evidence of scene quality.
- An empty `assets` section is valid only when the visible objects are all
  represented in `scene_objects[]` as procedural primitives, generated
  boundaries, terrain, wrappers, or solver-owned geometry, and their
  `asset_resolution` rows validate.

## Implementation Steps Rules

For plans that place assets or scene objects, `implementation_steps` must:

- Follow visible-entity placement order derived from the scene predicates.
- Each step introduces a reviewable visible entity or entity group. This may be
  a catalog asset in `assets[]`, a procedural entry in `scene_objects[]`, or both
  when they form one topology unit.
- Each step describes: (a) which asset or scene_object is created, (b) spatial
  relation to already-placed entities, (c) orientation or position rule.
- Wrapper-managed objects (Viper, Curiosity, TurtleBot, HMMWV, etc.) get their own
  implementation step that names the wrapper class explicitly, NOT a list of
  internal `.obj` files.
- NEVER group multiple distinct asset entries into a single step.

### Ordering: static scene first, moving bodies LAST

Within `implementation_steps` (and the corresponding order of `plan.assets[]`):

1. Place all **static** scene assets first, in dependency order: supports
   before supported (table before monitor, floor before chair).
2. Place moving / actuated bodies (rovers, vehicles, manipulators, any
   body driven by a motor or controller, any wrapper-managed robot) **LAST**,
   after the static scene is fully laid out.

Reason: the moving body needs the final scene geometry to choose a valid
spawn pose, and downstream code paths (camera follow, collision setup, control
loop) attach themselves to the moving body once the scene exists. Putting the
robot first forces re-derivation later and breaks `camera_target_body` look-up.

A plan that lists `curiosity_rover` / `viper` / `hmmwv` as the FIRST
implementation step (or first asset) is INVALID and will be rejected.

## A good source image does not mean a good mint — gate the SHAPE before the render

A spring press example needed a hand to press a spring. The mint pipeline produced an excellent
gpt-image-1.5 source: a clean palm-down hand and forearm on white, long axis roughly
2:1. The SAM3D reconstruction then collapsed it into a U-shaped bracket — two tapered
slabs and a base bar, no palm, no fingers, no thumb — and nothing downstream noticed
until two cameras rendered it at the first-frame gate, one iteration later.

The collapse was visible in the catalog row all along. The delivered AABB was
`nx 0.9981, ny 0.3229, nz 0.9956`: a near-square slab with a long-axis ratio of
**1.0025**. No hand-and-forearm has a square footprint. The manifest said `status:
ready` because the mint did not ERROR — it returned geometry, just not the geometry
asked for.

**Rule — a mint that returns is not a mint that succeeded.** When an entity's prompt
implies a shape with a known aspect (a limb, a tool, a bottle, anything markedly
longer than it is wide), commit the expected AABB long-axis ratio in the plan row and
check the delivered `catalog_record` against it at ASSET_PREP, before any body is
built. The spring press example's amendment set `>= 1.8` for an anatomical hand-and-forearm. A row
that fails the shape gate is treated exactly like a failed mint: take the declared
fallback, or re-route.

**And know when NOT to re-mint.** The reflex after a bad mint is one more roll. Ask
first WHICH stage failed. Here the image was good and the reconstruction was bad, so
a re-mint re-runs the identical failing stage on the identical class of input —
near-orthogonal, low-relief, thin-featured subjects are exactly where single-image
reconstruction collapses. The spring press example instead retired the mesh and built each hand from
nine boxes on one rigid body (palm, fingers, thumb, wrist, forearm, sleeve), all
carrying ONE explicit `ChVisualMaterial`. A video review of a separate spring example
also found this construction legible for a "by hand" event. A
deterministic composite cannot collapse, and when it reads badly the repair is an
edit to the committed shape list rather than another roll of a generator.

**Corollary for the fallback declaration.** A bare `primitive:box` fallback is not a
fallback for an entity whose objective says "recognizable" — it fails the same
objective the mint failed. Declare a composite, or accept that the objective is lost.

# Universal asset resolution contract

Every prompt family uses this contract. Demo folders, benchmark names,
and legacy `asset_tier` fields are not decision inputs. The machine-readable source
of truth is `contracts/asset_policy.json`; this document explains how PLAN records a result.

## One decision ladder

Apply explicit request constraints under `AGENTS.md` → "Request scope and rule
ownership", then classify every visible or physical entity once in this order.
For example, catalog-only requests select existing keys; an explicitly requested
articulated primitive robot uses the physical MBS construction route below.

1. Solver-owned boundary, terrain, fluid, or deformable geometry → the owning
   solver/procedural path.
2. Built-in vehicle or robot → the supported wrapper.
3. Articulated entity whose requested behavior cannot be represented by one rigid
   mesh → an MBS/wrapper construction for physical ownership. Then apply steps
   4–6 to each recognizable rigid component's appearance. A parent's
   `articulated_mechanism` reason does not exempt its components from this pass.
4. Exact, materialized catalog match with the right noun and proportions → catalog.
5. Object requested as a canonical shape itself (box, sphere, cylinder, capsule,
   cone, prism, plate, slab, rod, beam, tube, ring, ramp, wedge, or block) → primitive.
6. Any remaining recognizable rigid/static object → SAM3D.
7. If none of the above can represent the request honestly → unsupported; surface
   the limitation instead of relabeling the object as a primitive.

Physics and appearance are separate decisions. A suitcase may use an analytic box
for mass/contact while its visual source is SAM3D. A semantic noun is not a
`simple_shape` merely because a box would be a convenient collision proxy.

For a recognizable rigid component on a jointed body, use `recognizable_rigid`
with `physics_source: mbs` and the resolved catalog/SAM3D visual. Enable
collision by default, including for fixed objects and jointed components.
PLAN chooses primitive, analytic, catalog, CoACD or solver collision according to
the required contacts; a detailed visual mesh does not mandate mesh collision.
Choose geometry that preserves contact-relevant features and required responses.
To opt a physical object out, add the optional `collision_exemption` table column
with an explicit per-object reason and use `collision_source: none` only when
omitting collision preserves every required interaction. `nonphysical_visual` and
`instrumentation` entities are exempt. Keep geometric
members procedural where appropriate. Record each external component in `assets`,
its metric height in `asset_dimensions`, and its owning body/local transform in
`topology`. Attach the prepared visual to that body; do not create a second
independent dynamic body, replace its inertia from mesh appearance, or bridge
multiple moving bodies with one rigid mesh. Repeated components may reuse a key
while retaining distinct physical ownership. Inspect silhouette, material/texture,
orientation and projected legibility before accepting the prepared mesh; minting
success alone is not visual quality evidence.

## Required plan section

Every fresh or migrated plan contains `## asset_resolution`, even when it has no
entities. The `id` values cover every `name` declared in `## assets` and
`## scene_objects`.

```markdown
## asset_resolution
policy_version: 1

| id | object | kind | physics_source | visual_source | catalog_key | mint_prompt | collision_source | decision_reason | fallback |
|---|---|---|---|---|---|---|---|---|---|
| ground | ground slab | boundary | primitive | primitive | none | none | primitive | generated_boundary | none |
| suitcase | travel suitcase | recognizable_rigid | primitive | sam3d | travelSuitcaseHardShell | hard-shell travel suitcase, closed, four wheels, isolated product | primitive | needs_recognizable_surface | primitive:box |
| rover | Viper rover | robot | wrapper | wrapper | none | none | analytic | built_in_platform | none |
```

A plan with no declared entities uses:

```yaml
## asset_resolution
policy_version: 1
entities: []
```

Allowed `kind`, source, reason, and fallback values come only from
`contracts/asset_policy.json`. In particular:

- `catalog` requires a real key whose OBJ currently exists; resemblance by broad
  category is not an exact match.
- `sam3d` requires a future catalog key, a concrete single-object mint prompt, and
  a declared `catalog:KEY` or `primitive:SHAPE` fallback.
- PLAN resolves a fallback only after the sanctioned premint reports unavailability
  or failure; ASSET_PREP handles an asset that subsequently becomes unavailable.
  Record the reason and measured fallback dimensions before placement. The
  fallback must retain the required recognition cues; otherwise report the
  unresolved visual requirement instead of treating asset availability as success.
- `none`, `-`, `null`, and `n/a` are equivalent empty cells. Table cell text must
  not contain `|`.

Validate before publishing PLAN:

```bash
# (the plan checker was removed with the plan stage)
```

## ASSET_PREP and CODEGEN binding

After plan approval and before the Skill bundle/CODEGEN:

```bash
python3 scripts/assets/prepare_assets.py history/<run>/plan.md
```

The command batches all unresolved SAM3D rows through `gen_asset.py`, reuses an
exact catalog row, or records why it selected the plan-declared fallback. It writes
the transient resolver-owned `asset_manifest.json`, bound to the plan hash, policy hash, selected
catalog records, and mesh bytes. `plan_check.py` and `pipeline_ctl.py` both
validate this same receipt. CODEGEN must consume every
selected external catalog key; adding a mesh ad hoc in `simulation.py` is not a
second decision path.

For a diagnostic that must not invoke the GPU/API, `prepare_assets.py --no-mint`
exercises the declared fallbacks. It is not the normal generation route.

## A mint's PLANAR cell is an estimate until it materializes — re-cell before CODEGEN

The height rule below is not enough. A plan that lays out an indoor scene commits
`pitch`, row spans and surface bands from each mint's **estimated** x/z cell, and a
mint that lands wider than estimated invalidates every one of those literals at once.
`naturalists_cabin_specimens` lost `iteration_000` entirely to this: the mineral
cluster realized 0.3148 x 0.2311 against a declared 0.26 x 0.22 (+21.1 % in x) and the
butterfly case 0.7438 x 0.0581 against 0.56 x 0.07 (+32.8 %), which overlapped four
grouped pairs, overhung one table by 3.4 mm, and — because the undersized rows shrank
their prop bands — collapsed four surface occupancies below the 0.70 target.

So treat ASSET_PREP as a **measurement** step, not just a fetch step. After
`prepare_assets.py` and before the Skill bundle:

- read `nx/ny/nz` per delivered row out of `asset_manifest.json` and re-cell EVERY mint
  row in `current_contract` from those numbers;
- re-solve every pitch, row span, prop band and surface occupancy that consumed an
  estimated cell — a 21 % cell change is a group-pitch change, not a nudge;
- expect a committed placement to become geometrically impossible and RE-PLACE it
  rather than dropping it (two 0.3148 m clusters no longer fit side by side on a
  0.6359 m top, so one pair moved to a crate interior and `requested_instances` stayed
  at 98);
- re-run `prepare_assets.py` AND re-render the bundle at the new iteration path after
  the amendment, since both bind to the current plan bytes.

Cheapest defense: have CODEGEN **assert** each realized cell against its plan literal at
build time. That is what turned this from a burned render into a 5-second abort with 27
exact measurements attached — and the batched amendment then closed all 27 in one PLAN
round.

Corollary on retries: a mint that fails is not necessarily unavailable. Under peer GPU
contention 5/5 mints failed the first pass, then 2, then 1, then 0 across three
re-runs of the same command — `prepare_assets.py` skips what already materialized, so
re-running is cheap and strictly monotone. Retry before accepting a fallback that costs
the scene its subject; accept the fallback once a row has failed twice.

## Derive a mint's declared height from its MEASURED extents, never an assumed ratio

A minted mesh is scaled by one declared dimension, so that number must be computed from
the mint's actual normalized extents. In a floating log example the plan set the log's height from an
assumed ~3.4:1 long-axis:height ratio; the mint measured 4.363:1, so height 0.44 scaled
the long axis to 1.92 m, outside the plan's own [1.30, 1.70] band. The asset trap then
did exactly what it should -- it silently swapped in the declared primitive fallback, and
the mint the run had already paid GPU minutes for never appeared on screen. Read
`nx/ny/nz` off the materialized catalog row (or the OBJ) and solve for the declared
dimension; assert the scaled long axis lands inside the band and print both numbers.

## A mint can carry the SHAPE and drop the defining FEATURE — verify it before committing

`prepare_assets.py` reports `status: ready` for any mint that produced a well-formed OBJ.
It does not know what the object was supposed to look like. In a sunlit scene example the mint
`hangingPlantTrailingPot` ("hanging planter with trailing leafy vines") shipped a clean
6276-vertex mesh whose radial profile narrows monotonically above 30% of height
(rmax 0.233 -> 0.031) — a pot tapering into cords — and whose only `map_Kd` had a green
fraction of exactly **0.000**. The mint's own sibling reference PNG *did* show foliage
(green 0.077): the image-to-3D step dropped it. Scale and load were both correct, so every
mechanical gate passed and the defect only surfaced at the first-frame review, four
iterations in, after a full solve and render.

Before committing a mint, measure the feature that makes the object recognizable and
assert it, the same way `reference_dims.md` asserts the scaled long axis:

- **Foliage / colour-defined objects** — green (or the defining hue) fraction of the diffuse
  atlas. A plant whose atlas is 0.000 green is a pot.
- **Objects defined by lateral spread** (crowns, canopies, umbrellas, arms) — the radial
  profile by decile of height. A monotonic collapse above mid-height means the spread
  is missing.
- **Objects defined by an opening or a void** (baskets, cages, frames) — that the AABB
  fill ratio is well below 1.

A materialized catalog asset that HAS the feature beats a mint that lacks it. The sunlit scene example
resolved to `plantLargeFloor` (atlas green 0.78) and the re-mint was declined on the
grounds that the same pipeline had already dropped the foliage once. Check the catalog
for a feature-bearing candidate *before* spending the mint, and record the measured
feature value in the plan's `## asset_resolution` row so the choice is auditable.

### A feature assertion can be INVERTED — assert the COMPLEMENT too

Measuring only the feature's share lets the degenerate case pass with a high score. The
mint `satelliteBusSolarWings` ("satellite bus with two solar wings") shipped the wings and
nothing else: 95.7 % of its mesh area lay beyond 55 % of the half-span, with 0.008 m² of
slivers in the centre and a 0.035 m native thickness. The plan's check — *at least 30 % of
area beyond 55 % of the half-span, so the wings are present* — returned **PASS at 95.7 %**,
when that very number proved the bus was missing. It rendered as two detached plates.

So pair every "feature present" test with one that the feature ALONE cannot satisfy:

- **Silhouette continuity** — no empty gap wider than a stated width across the span.
  Two floating plates have a 0.30 m hole; a real bus-plus-wings has none.
- **Complement share** — the central band must carry a MINIMUM share of projected area
  (bus 0.92 vs the bare mint's 0.023) and a minimum thickness along the view axis
  (0.60 m vs 0.035 m).

Two further checks:

- **Single-view mints are flattened along the reconstruction axis.** `earthGlobeBlueMarble`
  measured 0.9288 / 0.5481 / 0.9996 — a globe squashed to 55 % in y. Solve the scale
  PER AXIS from the measured extents; one isotropic factor provably could not hold a
  [3.90, 4.10] band there (0.929 < 0.951). Never assert an isotropic band on the depth
  axis. It is invisible when that axis is the camera's view axis, which is often why the
  mint looked acceptable in the reference image.
- **Assert luminance against the MEASURED background, not by eye.** The dark-navy panel
  atlas rendered at footprint luminance 0.063 against a 0.133 background — the subject was
  *darker than space* and read as a hole in the frame. A committed floor
  (`>= 0.30` and `>= background + 0.15`) catches this before a solve is spent; pair it with
  a ceiling on clipped pixels so the fix cannot overshoot into a blown specular highlight.

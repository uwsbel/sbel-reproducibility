# Reference dimensions — real-world metric anchors for the scaling list

Read this when deciding the real-world size of mesh assets (the `size` of each
entity in `spec.json`). It is the chrono-agentic analogue of the
SAM3D design-agent's metric-sizing step: the catalog `{nx,ny,nz}` are **native,
non-metric** mesh extents (arbitrary author/SAM3D scale; `ny` is only the
height *denominator* `add_mesh` divides by). The real-world size of every mesh
asset is decided **here, in the plan**, by you (the plan agent), then `add_mesh`
scales the mesh uniformly to it (`scale = height / ny`, footprint follows the
mesh aspect ratio).

## Rule: category is ground truth

For each asset, identify its **object category** from the prompt + catalog key,
then assign a real-world **height in meters** from the anchors below (or your own
category knowledge when the category is absent). Do NOT read size off the mesh —
the mesh scale is arbitrary. If you must guess (uncommon category), pick a
sensible value and mark it `(inferred — verify)`.

`height` is the FULL standing height of the object as it rests (floor to top),
because `add_mesh(height=...)` scales the whole mesh by it. Width/depth follow
the mesh aspect ratio automatically — you only choose height.

## Anchor table (typical full height, meters)

**Furniture (floor-standing)**
- dining / work table, desk: **0.74–0.78**
- coffee table: 0.40–0.45 · side / nightstand: 0.50–0.60 · console table: 0.80
- dining chair (full, incl. back): **0.85–0.95**  · seat surface: 0.45
- office chair (full): 1.00–1.10 · stool: 0.55–0.75 · bar stool: 1.05
- sofa / couch: 0.80–0.90 (seat 0.45) · armchair: 0.85
- bed (mattress top): 0.55–0.65 · bed (incl. headboard): 1.0–1.2
- bookshelf / bookcase: 1.6–2.0 · cabinet / dresser: 0.8–1.5 · wardrobe: 1.8–2.2
- fridge: 1.7–1.9 · stove / oven: 0.90 · dishwasher / washer: 0.85–0.90
- kitchen counter / island: 0.90 · microwave: 0.28–0.32 · toaster: 0.20
- TV (screen): 0.5–0.7 · TV cabinet / stand: 0.45–0.55 · floor lamp: 1.5–1.7
- toilet: 0.40–0.45 · bathtub: 0.55 · sink / vanity: 0.85

**Tabletop / handheld / small props** (these go ON a surface via PLACE-ON)
- monitor (on stand): 0.40–0.50 · laptop (open): 0.02–0.30 · keyboard: 0.03
- desk lamp: 0.40 · book: 0.03–0.25 · mug / cup: 0.10 · bottle: 0.20–0.30
- plate / tray: 0.03 · small box / parcel: 0.15–0.40 · potted plant (table): 0.30
- tool (hand): 0.05–0.30 · phone / tablet: 0.01–0.25

**Outdoor / site props**
- pine / oak tree: 3.0–8.0 · bush / shrub: 0.6–1.5 · boulder / rock: 0.4–1.5
- traffic cone: 0.45–0.75 · barrier / jersey: 0.8–1.1 · pallet: 0.15
- trash can: 0.50–0.9 · bench: 0.45 (seat) · bollard: 0.9 · crate: 0.4–0.6
- shipping container: 2.6 · bike (upright): 1.0 · bike rack: 0.7

(Anchors are ranges; pick a point value per asset. Categories not listed: use the
nearest analogue + your own knowledge, mark `(inferred — verify)`.)

## Relative-consistency self-check (MANDATORY before finalizing)

After filling `## asset_dimensions`, verify the heights are **mutually
consistent** — the absolute anchors are necessary but not sufficient. Check at least:

- **Chair vs table**: any chair that tucks under / sits at a table must have
  *seat height* < *table-top height*. A dining chair full-height (~0.9) being
  taller than its table top (~0.75) is fine ONLY because the seat (~0.45) is what
  goes under; never let a chair's *seat* exceed the table top. (This is the classic
  "chair bigger than the table" defect — guard it explicitly.)
- **Desktop object vs its surface**: a PLACE-ON child's height must be small
  relative to the parent (a monitor ~0.45 on a desk ~0.75 is fine; a "monitor"
  scaled to 1.5 is wrong) and must fit the parent's clearance to anything above.
- **Same-category coherence**: two tables in one scene should be within ~20% of
  each other unless the prompt says otherwise; likewise chairs, shelves.
- **Human/robot scale**: props a TurtleBot/Viper or a person interacts with must be
  reachable — a counter ~0.9, a shelf level the robot reaches, etc.

If a check fails, adjust the offending height(s) and re-check, then write the
final list. Codegen takes each `add_mesh(height=...)` straight from this list and
must NOT re-guess (re-guessing reintroduces the inconsistency and risks
double-scaling — see `skills/feature/assets/reference/add_mesh_contract.md`).

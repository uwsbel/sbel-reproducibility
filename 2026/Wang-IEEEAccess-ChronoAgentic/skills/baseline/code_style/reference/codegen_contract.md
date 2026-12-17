Part of the code_style skill — the canonical codegen contract for the `skills/` set.

# codegen_contract.md — the codegen contract for `skills/`

The prepared CODEGEN context embeds this core once and the applicable indoor
supplement. Do not reread embedded files. Apply the user's resolved request and
`AGENTS.md` precedence; linked details stay binding when their condition applies.

## Deliverable and component parity

- Build every component in the approved plan at its committed parameters. Lean
  style removes ceremony; it never removes joints, constraints, sensors/noise,
  props, drivers, terrain, tires, ROS handlers or required structure. Compare the
  stripped deliverable with the plan before ACCEPT; restore anything missing.
- Use public PyChrono APIs plus stdlib/numpy/matplotlib. Implement construction,
  loading, materials, stepping and sensors inline; no `chrono_auto` or project
  coupling helpers. The sanctioned boundaries are review-only `pipeline_runtime`,
  causal air (the script builds its own case).
- Open with imports; use flat, densely commented code without module docstrings,
  `# ===` banners, `AddGrid`, broad/named-exception try/finally scaffolding, or a
  speculative constants block. Preserve required structures such as ROS
  `def main()` and its guard. The truth tablecloth mkdir/OSError guard remains its
  narrow exception. Do not add CSV/matplotlib ceremony to the scored core.
  Explicitly requested plots, data arrays, timed stops and other outputs remain
  scored substance; pipeline-added CSV is a review mirror.
- Keep the script standalone: no cross-run references such as "the previous
  script" or "Stage 1/2/3". Historical style rationale is in
  [style_fingerprint.md](style_fingerprint.md), only needed for a parity dispute.

## Physics, rendering and construction

- Physics owns protagonist motion. Initial setters are allowed; stepping must not
  overwrite protagonist poses/velocities or prescribe a motor trajectory to mimic
  natural response. Use forces, contacts, constraints, fluid traction or explicitly
  requested physical actuators. Cameras/proxies may follow solved state without
  unavailable required backends block the run.
- Follow the selected system/feature owner for collision initialization, wrappers,
  FEA element-family solver/timestepper, FSI/SCM and origin conventions. Contact
  scenes require collision; only pure jointed MBS without contact may omit it.
  A renderer or style simplification never waives physical components.
- Follow [render](../../render/SKILL.md) for report-selected headless sensor rendering
  (including supported Metal), camera cadence and loop selection. Keep the
  time-bounded stop scalar and sensor pump in the deliverable. Advance the owning
  physics solver exactly once per iteration; wrapper Advance must not be followed
  by a duplicate DoStepDynamics. User-requested window/no-render exceptions remain
  owned by render. Required sensor settings include the planned noise, lag,
  exposure/collection window, update rate, offset pose, lights, save/access filters.
- Assert pinned construction counts, family splits and attachments before RUN;
  log realized and contracted values together. Use named `derived_constants`
  directly. Check rounded dimensions with the contract's relative band, reporting
  both values; 1–2% is a typical example, not permission to change a pinned bound.
  Reserve exact tolerances for true arithmetic identities. Compute named physical
  constants from their definition, never the nearest sweep sample. Report a
  suspected plan defect with evidence while retaining the committed model.
  Detailed rules and measured examples: [construction_checks.md](construction_checks.md).
- Populated indoor construction requires its exact inventory ledger before sensor
  setup. Every indoor scene requires the one-shot dedicated top-down manager;
  [indoor_codegen.md](indoor_codegen.md) owns both procedures.

## Data output

Choose only the planned output; do not invent prints or diagnostics.

| Scenario | Scored output, retained after strip |
| --- | --- |
| Mechanism/vehicle/pendulum with a physics log | Exact [print_templates.md](print_templates.md) idiom, including the vehicle mass banner where required |
| Scene layout | Inventory parity when applicable, seed, overlap, land-fit and settle tables from support_surfaces |
| Sensor cameras | Planned ChFilterSave and buffer access chain |
| ROS | ChROSPythonManager, handlers and Update calls |
| Explicitly requested plots/data arrays | Requested output, even when it uses CSV/matplotlib |

The indoor arrangement-only top-down camera is the explicit review-only exception;
it cannot be the scene's sole renderer. Pipeline CSV mirrors never replace scored
prints or requested outputs.

## Numeric evidence

- Hold a BY-VALUE getter result before accessing its members; copy BY-REFERENCE
  positions/quaternions or capture scalars before stepping. Temporary members and
  live pre-step handles can silently corrupt measurements.
- Sample relational witness channels in one declared phase. Preserve the exact
  pre-step command/load snapshot if comparing it after stepping. Measure events,
  contact transitions and extrema every physics step; retain their first step and
  interval maximum for lower-rate CSV. Accumulate only inside the plan's window.
- Before a witness repair RUN, replay the final detector block against prior
  retained CSV/frame evidence when required by preflight or the controller. Bind
  only run-relative `.csv`/`.png` paths owned by the expected prior iteration;
  logs and corroborating evidence from other iterations belong in labelled prose.
  Full lifetime/API and replay rules: [telemetry.md](telemetry.md).
- Calibration values/durations belong in the approved plan and matching source;
  use a fresh controller iteration, obey reachability/stopping rules, and close
  the gate before ACCEPT. Summarize sweeps as one row per cell; never read all
  logs wholesale. Retire closed search scaffolding while retaining every live
  witness. Details: [repair_evidence.md](repair_evidence.md).

## Pipeline bridge & strip

The public ABI, evidence declaration, barrier order and cache protocol are owned
by `docs/pipeline/bridge.md`. Tagging and acceptance are owned by
`docs/pipeline/accept.md`; these are available independently of skills.
For skill-enabled PyChrono integration examples, read
[recording_integration.md](recording_integration.md), and
[indoor_codegen.md](indoor_codegen.md) for indoor sensor/ledger construction.

## Strip guardrails and acceptance

Use the public strip contract without adding another gate. Keep definition order
and requested component/output parity when removing instrumentation.
[strip_safety.md](strip_safety.md) supplies optional multiline/residue/order examples.
`validate_inputs` covers source integrity and existing plan preflight; no independent
API/physics/render/style lint stage is added by old feature lessons. Repairs preserve
launched evidence and use a new immutable iteration.

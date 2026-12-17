# Telemetry lifetimes and witness measurement

Read before implementing state snapshots or relational/event witnesses.

- **Never chain off a BY-VALUE return.** `GetReaction1()`, `GetReaction2()`,
  `GetFrame1Abs()`, `GetFrame2Abs()`, `ChLineSegment.GetFrame()`, `GetTotalAABB()` and
  `GetBoundingBox()` hand back a C++ temporary; `link.GetReaction1().force` or
  `seg.GetFrame().GetPos()` frees it before the member reference is used, and the read
  returns freed memory. Hold it first (`wr = link.GetReaction1()`, `fr = seg.GetFrame()`).
  The corruption is PARTIAL — one component can come back correct while its siblings are
  `1.198e-313` — so a witness reading a single axis certifies a number nobody solved.
  Reference-returning getters (`GetFrameRefToAbs()`, `GetFrameCOMToAbs()`) are safe to
  chain. Full case history: [reaction and energy](../../../feature/joints/reference/reaction_and_energy.md).
- **Never hold a BY-REFERENCE return across a step.** The mirror image of the trap above,
  and the more dangerous of the two because nothing ever looks wrong. `body.GetPos()`,
  `GetRot()`, `GetPosDt()`, `GetRotDt()`, `GetAngVelLocal()` and `GetAngVelParent()` return
  a **live reference into the body**, not a copy, so a handle taken before
  `DoStepDynamics()` reads the **post**-step value afterwards. Probe-verified on the 10.0
  build: a held handle went `10.0 -> 9.99946045` across ten steps while
  `chrono.ChVector3d(body.GetPos())` correctly kept `10.0`. Any before/after delta built
  this way collapses toward zero — in an energy accounting example it silently zeroed `m g dz` and made the
  whole energy budget unmeasurable, with every printed number still plausible. Copy it
  (`p0 = chrono.ChVector3d(body.GetPos())`, `chrono.ChQuaterniond` for `GetRot`) or capture
  the scalar you need (`z0 = body.GetPos().z`) before the step.
- **A relational witness samples one phase, not two.** If a command, rest length, or
  load is computed before `DoStepDynamics`, retain the exact scalar snapshot used and
  log that snapshot with every channel compared to it. Do not call the driving getter
  again after the step and compare that newer value to the pre-step command. Conversely,
  a purely post-step identity reads all operands after the step. Name the phase in the
  witness row (`sample_phase: pre_step|post_step`). On a witness-related repair,
  `preflight_checks.detector_replay: required`—and, automatically, any repair after
  an authoritative iteration with witness rows—makes CODEGEN extract the final detector
  block verbatim and replay it over the previous iteration's CSV/first frame; its
  hash-bound receipt in the transient codegen report returned by `pipeline_view.py`
  is checked before RUN.
  **Write `detector_replay_source:` paths RUN-RELATIVE** (`iteration_001/simulation_data.csv`),
  never repo-relative. `validate_detector_replay` does `os.path.join(run_dir, relative)`
  (`scripts/pipeline/pipeline_ctl.py`), so a repo-relative path doubles the run prefix and the launch is
  rejected with `detector replay source is missing/outside the run` even though the file exists
  and its hash is right. Before publishing the marker, re-read the receipt's own
  `detector_replay_source:` value and verify that it resolves under `run_dir`.
  **The mechanical check is enforced:** `scripts/pipeline/make_repro.py` refuses to publish the codegen completion marker at all while any
  `detector_replay_source:` line in the sibling report is absolute, repo-relative, missing under
  the run dir, or not a CSV/frame; it exits 2 and names the offending line. You will therefore see
  this as a `make_repro` failure at your own desk instead of an `advance` rejection after
  `record.json` has already frozen the iteration. Two adjacent traps ride along: every
  source must sit INSIDE `expected_iteration`, and `expected_iteration`'s automatic resolver scans
  prior run logs for `^W\d+`, which silently misses this repo's `[W1] …` print idiom and so falls
  through to the plan's `detector_replay.source_iteration`. Bind exactly the sources that iteration
  owns; keep a corroborating CSV from another iteration as labelled prose, not as a second
  machine-parsed `detector_replay_source:` line. **The same applies to a `run.log`, and it is
  the easier mistake to make**: a stage log is not a retained CSV/frame input, so binding it
  alongside the CSV is refused with `detector replay source is not a retained CSV/frame input`.
  A refused launch can already have written `record.json`, making that iteration
  immutable to the code role even when only the replay-source declaration needs repair. Declare only
  `.csv`/`.png` sources on the first try; cite the witness prints the numbers were
  cross-checked against as labelled prose beneath the machine-parsed line. Not mechanically
  greppable by `lint_simulation.py` — the field lives in the transient codegen report, not
  in `simulation.py`.

## A witness reads at STEP resolution and is scored over its PLAN WINDOW

Two halves of one failure mode, both of which pass every arithmetic check while
measuring the wrong thing. Check both before launching a run.

**Sample-rate aliasing.** The script logged `sys.GetNumContacts()` instantaneously
at the 50 Hz CSV cadence while NSC resolved a wall impact inside the 1 ms steps
between two samples. The `contacts` column therefore read 0 at every sampled row
for 0.4 s AFTER the collision, the "end this window at first contact" gate never
fired, and a post-window continuity witness measured flight-path angle straight
through the impact: 113.671 deg against a 4.00 deg bound. The physics was fine;
only the reading was wrong.

Read any event-like quantity (contacts, thresholds crossed, extrema) after EVERY
`DoStepDynamics`, not at the logging cadence. Record the first triggering step in
its own variable and let the sampled column carry the INTERVAL maximum, so a row
can never report 0 for an interval that contained the event. Doing so is also
what makes the witness auditable from the retained CSV afterwards.

**Ungated accumulators.** In the same script, three excursion maxima
(`max_speed_excursion`, `max_alpha_excursion`, `max_abs_sideslip`) were updated
unconditionally inside the stepping loop and then scored as globals, although the
plan's `witness_scope` said coverage is not scored after the glide window. They
reported a 171.9 deg angle of attack — the subject tumbling on the floor, long
after the scored window. Gated to the window, all three are exactly zero.

Every accumulator that feeds a witness carries the witness's window with it.
Update it only while inside that window, and prefer committing it as a CSV column
over keeping it in a Python global — a column can be re-derived and audited by a
reviewer, a global cannot.

The general rule behind both: **a witness is a measurement of a specific quantity
over a specific interval, and BOTH halves are part of the contract.** A number
that is arithmetically correct over the wrong interval is not a weaker result, it
is a wrong one, and a review that checks scoping will find it.

Neither half is a linter rule, and the reason is worth recording. The
sample-aliasing bug is not a keyword: the burned script and the repaired one both
call `GetNumContacts()` exactly once, and differ only in WHERE that call sits
relative to `DoStepDynamics` and the logging cadence — a distinction that needs
the loop's control flow, not a regex, and any pattern loose enough to catch it
also fires on correct scripts that log contacts deliberately. The ungated
accumulator is likewise a scoping fact: `max_x = max(max_x, ...)` inside a
stepping loop is correct or incorrect only relative to the plan's
`witness_scope`, which the linter does not resolve per-witness. Both belong to
review, and both were in fact caught there.

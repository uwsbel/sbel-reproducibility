# Repair and calibration evidence

Read for an open calibration gate, a parameter sweep, or retiring closed diagnostics.

- **A parameter sweep emits a SUMMARY TABLE, not a pile of logs.** A ladder or grid
  writes one log per cell, and reading them back is how an iteration turns a 100k-token
  repair into a 1M-token one: one parameter sweep wrote **939,475 words = ~1.25M
  tokens** across 76 cell logs. Never `cat` a sweep directory. Print one row per cell —
  the swept value, the gated quantities and the verdict — to stdout as the sweep runs,
  so the decision is made from the table and a cell log is opened only when one row
  needs explaining. Keep the per-cell logs on disk as evidence; just do not read them
  wholesale.
- **Retire instrumentation for an axis closed by measurement.** Scripts in a long repair
  chain can grow unchecked — one measured script went 544 → 1891 lines across 13 iterations and never
  shrank, so every fresh agent re-read ~30k tokens of prints for axes (K_D, CG
  longitudinal, the removed speed loop) that had been closed for iterations. When the
  plan records an axis closed, delete its sweep scaffolding and drop its diagnostic to a
  single line stating the closed value and where it was closed. A witness that still
  gates stays in full — this is about dead search machinery, never about live gates.

## Calibration values

For an open `## calibration_gate`, each tested value and duration belongs in the
approved plan and its matching source literal. Use a new iteration and the shared
controller. Do not add a `knobs.json` override or invoke the retired stage runner.
The plan's declared search range, reachability proof and measured stopping rule
still apply; close the gate before acceptance. Historical overrides remain readable
for reproduction but are not a second execution pipeline.

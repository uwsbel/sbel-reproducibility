---
name: code-style
description: >-
  REQUIRED for every generated script in the skills set. Makes generated
  simulation.py read like the expert truth*.py reference demos, matching their
  component set AND size (parity, not minimization): flat and densely commented
  with no engineering ceremony, but reproducing every substantive simulation
  component the truth has. Isolates frame/video capture so the strip removes ONLY
  the recording scaffolding while the truth-style data output survives in the
  scored core. Trigger keywords: code style, truth-style, review-only, strip,
  scored core, output form, print idiom, parity.
metadata:
  compatibility: "pychrono 10.0 (9.0.x back-catalog — see baseline/pipeline/reference/pychrono_10_deltas.md)"
  domain: style
  tier: baseline
  set: skills
---

# Skill: code_style

The canonical [codegen contract](reference/codegen_contract.md) owns optional
style and PyChrono integration knowledge. Public component/output requirements and
instrumentation/strip interfaces live in `docs/pipeline/`. The prepared CODEGEN
context already embeds its core and applicable indoor supplement: read those once.
In manual routing, open the contract first and follow only applicable references.

## Fast path

1. Implement the complete approved model and requested output in idiomatic public
   PyChrono. The core contract defines the exact style and sanctioned boundaries.
2. Use the plan-selected API skills; their signatures and solver rules remain
   authoritative. Resolve uncertain APIs through the report-selected runtime/RAG.
3. Apply the contract's bridge and strip guardrails before RUN. Check the prospective
   stripped script, including definition order and component completeness.

## (A) Truth-style fingerprint

Use the core contract's deliverable rules. Read
[style_fingerprint.md](reference/style_fingerprint.md) only for a style/parity dispute.

## (B) By-scenario OUTPUT-FORM router (the load-bearing rule)

The single output table is in [Data output](reference/codegen_contract.md#data-output).
For a planned physics log, use [print_templates.md](reference/print_templates.md).

## (C) Pipeline bridge: what is `# review-only`

Use [Pipeline bridge & strip](reference/codegen_contract.md#pipeline-bridge--strip).
Indoor inventory and the dedicated arrangement still are in
[indoor_codegen.md](reference/indoor_codegen.md), included for applicable scenes.

## (D) Five strip-safety guardrails (do NOT alter)

All six current guardrails, including definition order, are maintained in
[Strip guardrails and acceptance](reference/codegen_contract.md#strip-guardrails-and-acceptance).
Read [strip_safety.md](reference/strip_safety.md) for multiline/residue/order examples.

## Conditional references

| When implementing | Read |
| --- | --- |
| Counts, attachments, derived constants, rounded mesh dimensions, named sweep values | [construction_checks.md](reference/construction_checks.md) |
| Body-state snapshots, relational/event witnesses, detector replay | [telemetry.md](reference/telemetry.md) |
| Calibration, parameter sweeps, retiring closed diagnostics | [repair_evidence.md](reference/repair_evidence.md) |

## ACCEPT self-check (self-verify before writing the file)

Use the contract's acceptance/strip checklist against the prospective deliverable;
its checks are not duplicated here. Preserve requested sensor/ROS/data output and
all planned physical components through strip.

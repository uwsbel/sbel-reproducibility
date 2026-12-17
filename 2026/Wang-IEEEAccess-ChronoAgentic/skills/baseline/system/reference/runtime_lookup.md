# Optional runtime/API knowledge

This is a knowledge source, available only when the run permits skills/runtime API
lookup. Public runtime selection and user-owned setup remain in
`docs/pipeline/environment.md`; this file does not authorize capability probes,
environment switching or configuration repair.

## Lookup discipline


- PLAN: retrieve an architecture map for a subsystem the skills do not cover.
- CODEGEN: retrieve signatures absent from the routed API recipes before coding.
- Fix loop: a Chrono AttributeError/TypeError/SWIG signature error requires an
  applicable permitted reference before another attempt. Previously read skill
  recipes or retrieved Python examples count; a new query is needed when they do
  not support the proposed call. Never guess successive spellings or operator
  overloads. Record `source: <skills/path:line or rag:returned-source>; api: <call>;
  supports: <specific support or limitation>` in `knowledge_used` (or the manual
  codegen report's `## knowledge_used`). Do not invent a citation.
- Distinguish C++ declarations, exposed Python bindings and system-factory cases.
  Finding one does not prove the others. Prefer a matching Python usage/signature;
  a C++ source may instead establish that a factory case is unsupported. State
  which claim the reference actually supports and what remains unverified.
- Use `search_chrono`, `/rag`, or `python3 scripts/runtime/rag.py search QUERY`.
- Refer to artifacts by path. Service responses are bounded; open a full log only
  when its summary lacks needed evidence. Do not copy hashes by hand: review
  contexts and findings submission bind them mechanically.
- The prepared CODEGEN context contains its plan view, checked skill route and one
  codegen contract. Read additional feature references on demand.


## Inspect permitted installed APIs


This section applies only when the run explicitly permits installed-runtime
introspection. A skill or RAG permission alone does not grant it; experiment
restrictions take precedence. When prohibited, use only permitted references and
the authoritative execution error; do not run these commands or substitute a
probe. When separately permitted, use the report-selected, activated child to
query the needed API directly; for example:
```
"$CHRONO_PY" -c "import pychrono as c; help(c.ChLinkLockGear)"
"$CHRONO_PY" -c "import pychrono.vehicle as veh; print([m for m in dir(veh) if 'Visual' in m])"
```
An available method name alone does not prove a supported overload or a valid
calling form. Record the applicable signature/example and remaining uncertainty.
Known 9.0.x↔10.0 renames (mesh index accessors, sensor lens enums, area lights,
FEA mesh module) are tabulated in [the version reference](../../pipeline/reference/pychrono_10_deltas.md) —
check it first.


## Source-build compatibility lessons

These are implementation/maintenance lessons, not additional pipeline steps.
Use existing failure evidence and authorized repair ownership; agents must not
replace the user-generated capability report.


The sensor module may import correctly while the pipeline launcher still needs
platform support. Preserve the report-selected conda activation hooks AFTER
`chrono_env.sh` clears PYTHONPATH. The detached launcher must activate in its own
shell and then `exec` Python: `conda run` inside that launcher introduces a child
PID and correctly fails the exact launcher/worker provenance check. Codegen
fingerprinting must likewise retain the activated source-build import path.

macOS has no `/proc/<pid>/stat`. Controller, worker and runtime barrier use the
same kernel process birth token through `pipeline_runtime._process_stat`; on
Darwin this is `proc_pidinfo(PROC_PIDTBSDINFO)` start timeval, with zombie
rejection. Never replace identity checks with PID-only matching.

Guard optional ROS setup files with `-f` before sourcing them. Apple's Bash 3.2
can terminate on a missing source file under `set -e` despite `|| true`, leaving
an empty worker log. Regression coverage: `test_pipeline_process_identity.py`.

A Metal camera base class does not establish GPU visibility inside a sandbox.
The observed stalled first frame sampled inside `RenderCameraColorCpu`; installed
renderer source says this fallback is selected when no Metal device is visible.
Terminate that exact worker and launch a fresh controller-owned iteration with
authorized GPU access. Do not replace the sensor renderer or run duplicate
physics probes. These launch failures cannot be detected by simulation-source
lint because they depend on shell, process and GPU access at runtime.

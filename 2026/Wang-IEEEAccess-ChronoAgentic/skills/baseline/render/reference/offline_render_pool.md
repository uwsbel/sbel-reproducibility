# Offline rendering of cached visual state

Read only when changing lights or deforming geometry require controller-authorized
render children. They replay the owning feature's complete saved visual state; this
is never permission to launch a second physics run.
The replay API is owned by [OptiX constraints](optix_constraints.md).

## Offline render pool: never `wait()` without a deadline

The one-frame-per-subprocess offline renderer (used whenever lights move, since OptiX lights
cannot be repositioned after creation) dispatches many short-lived children. Concurrently
launching OptiX/CUDA children race at startup: in a vehicle following example, 7 of 240 one-frame children
(~3%) deadlocked in `futex_do_wait` having burned ~1 s of CPU each, GPU idle, never rendering
a pixel — scattered job indices, only on the second camera, after the first had completed
121/121 cleanly.

The flake is survivable. What is not survivable is this shape of pool:

```python
while len([j for j in active if j[2].poll() is None]) >= POOL:
    [j for j in active if j[2].poll() is None][0][2].wait()   # UNBOUNDED — one hung child
                                                              # stalls the sweep forever
```

That cost the vehicle following example a completed 8 s solve plus a passed physics verdict and a passed
arrangement verdict — all produced, all discarded, because the run could not exit. The failure
surfaced only as `render subprocesses failed: 7 of 240 jobs` after the pool had otherwise
finished every frame.

Required shape:
- **per-child wall-clock deadline**, then kill. Measure the normal per-child period first
  (~0.85 s here) so the deadline is generous by orders of magnitude — 60 s caught all seven.
- **bounded retries** (2–3), clearing the child's scratch dir first so a retry cannot inherit
  a partial PNG. Fail the run only when a job exhausts its attempts, and name that job.
- **artifact-presence check: exit 0 is NOT sufficient.** Verify the PNG (and any per-frame CSV
  the witnesses need) actually exists and is non-empty.
- prefer **serial dispatch** if the budget allows — it removes the startup race outright rather
  than catching it. Serial cost here was ~4.4 min vs ~2.5 min at pool 2, against a 30 min
  budget. Not racing is the fix; retry is the net.

**Budget note for the cached-snapshot profile:** `source_without_render` blanks render-only
region bodies but retains line POSITIONS, so the physics hash is invariant to region *content*
but not to region *line count*. Any material addition to render-only code therefore invalidates
the physics cache. Accept the re-solve rather than cramming logic to preserve a hash — but know
it will happen, and verify afterwards by hashing `simulation_data.csv` and the snapshot cache
against the previous iteration (in the vehicle following example both came back byte-identical, proving the physics
had not moved).


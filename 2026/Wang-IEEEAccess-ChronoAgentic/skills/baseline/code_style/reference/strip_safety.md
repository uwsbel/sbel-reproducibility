# Strip safety details

The core contract states all six guardrails. Read these examples when tagging
multiline instrumentation, diagnosing residue, or checking definition order.
Recording/CSV/matplotlib names below refer to pipeline instrumentation; explicitly
requested plots and data outputs remain scored core as the main contract states.

**A single-line tag is not a statement-level tag.** `deliverable.py strip` removes only the
physical line carrying `# review-only`; it does not understand that the line belongs to a
multi-line Python expression. Never put the tag only on the final line of a multi-line list,
dict, call, or condition—the strip can delete the closing bracket/parenthesis and make the
deliverable fail only at ACCEPT after all RUN stages. Wrap the **entire** multi-line statement
in balanced block markers instead:

```python
# >>> review-only >>>
fieldnames = [
    "time",
    "position",
]
# <<< review-only <<<
```

`validate_inputs` (`deliverable.check_source`) strips, parses, and checks undefined names in the
prospective deliverable before RUN. Treat any strip-gate failure as a CODEGEN failure; never defer it to
`accept.sh`.

## (D) Five strip-safety guardrails (do NOT alter)

`deliverable.py strip` validates the stripped result with `ast.parse` **and** an
undefined-name AST check (it hard-fails ACCEPT if a name LOADed by the surviving core
was Stored only on a stripped line, the `render_every`/`driver_inputs` class of bug).
Enforce all five:

1. **All recording state is self-contained in the review-only set.** No recording name
   (`rec`, `REC`, `frame`, the CSV writer/handle/path, any matplotlib object) may be
   read by an untagged line.
2. **Prefer block wrappers** (`# >>> review-only >>>` … `# <<< review-only <<<`) for any
   multi-line recording stanza — a per-line tag can be forgotten on the increment line.
3. **The scored loop advances its owning physics solver exactly once per iteration.**
   For a wrapper-owned system, Advance already steps it; an external system follows
   the owning loop recipe. Never step the same system twice. Any
   legacy cadence set (`render_fps`, `render_every`, an `if REC:` extra-steps batch)
   and any `frame` counter (both its `= 0` init and every `+= 1`) must be fully
   review-only tagged — these appear only in back-catalog / window-override code.
4. **No untagged line references a CSV path / writer handle / matplotlib object.**
   The strip is LINE-oriented and `deliverable.py check`'s residue check reads protocol
   identifiers in the stripped code (reserved names such as `CHRONO_RECORD`/`REC`, bridge
   imports, env-key strings; comments are not scanned), so a recording statement whose
   continuation lines are left untagged either breaks the parse or leaves a pipeline token
   behind — and rejects the deliverable at ACCEPT, after every RUN stage has been paid for.
   Tag every continuation line, or wrap the stanza in block markers.
5. **Self-check before commit:** mentally delete every review-only line, re-read the
   core; if any identifier is now undefined, its *definition* was mis-tagged — move the
   definition into the core, or move the use into the review block.

## Sixth strip guardrail: ORDER, not just existence

The five guardrails above keep a name *defined* after the strip. They do not keep it
defined *early enough*. For example, a loop variable was bound on a
`# review-only` line and read from a surviving line above its next binding: the
unstripped file ordered correctly, `lint_simulation.py` passed, the run executed and was
accepted on physics, arrangement AND video — and only then did `accept.sh` reject the
deliverable with `rr` read at module scope before its only assignment.

**That repair cannot be made in place.** An executed iteration's `simulation.py` is
hash-bound evidence; editing it makes the accept gate fail with `execution inputs changed
after launch`, and nothing stores the original bytes. A strip-order defect therefore
always costs a WHOLE NEW ITERATION — the one class of defect that survives every
pre-run gate and every review.

So: verify the PROSPECTIVE DELIVERABLE at codegen time, not the file you wrote. Cut it
with `deliverable.py strip`, `py_compile` the result, and scan the stripped tree for
module-scope use-before-assignment. `validate_inputs` checks the stripped projection only
against a flat module-wide set of bound names, so an order defect still passes it; the
order scan is yours. The cheapest structural habit is to give module-scope loop
variables names that are not also bound inside review-only blocks. For example, rename
three reused `i` loops to `gi` / `shp` / `gk` so each name has exactly one meaning.

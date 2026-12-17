# Contact: audits

Read when: Contact census, support/no-contact claims, body force readings or contact callbacks.

These detailed cases retain the original measured recipes. Their numeric examples
are not permission to change user-owned plan values. Relative `reference/` paths
refer to `skills/feature/contact/`. Current repo and entrypoint hard rules take
precedence over historical examples.

### `GetNumContacts()` counts manifold SLOTS, not touching pairs — audit with a report callback

A witness of the form "exactly 2 contacts" written against `sys.GetNumContacts()` fails on a
perfect run: the raw count read 2-8 on the repaired [wheel with a sphere proxy at R](rolling.md#a-rolling-cylinder-wheel-on-a-box-road-chatters--give-the-wheel-a-sphere-collision-proxy-at-r), because Bullet keeps cached and
dormant points in the manifold. Count what you actually mean by classifying every *reported* point:

```python
class ContactAudit(chrono.ReportContactCallback):                 # review-only witness
    def __init__(self): super().__init__(); self.tyre = 0; self.foreign = 0
    def OnReportContact(self, pA, pB, plane, dist, eff_rad, F, T, mA, mB, constraint_offset=None):
        ...  # classify by the touching bodies / point location, then count
```

The selected PyChrono 10.0 binding passes a final `constraint_offset` integer.
Omitting it raises `TypeError` when contacts are reported. The optional default
also permits older bindings that omit this argument; verify the installed
`ReportContactCallback.OnReportContact` signature when adapting the callback.

The raw `GetNumContacts()` is still worth printing beside it, labelled as a diagnostic.

### Rolling friction silently breaks `ReportAllContacts` (10.0 upstream bug) — zero it to census

A non-zero `SetRollingFriction`/`SetSpinningFriction` anywhere on a censused contact pair makes
`ReportAllContacts` return **zero contacts on every other step** while `GetNumContacts()` stays
correct. Full reproduction, root cause and the composite-material MIN rule that lets you fix it
from one side of the pair: [PyChrono 10 deltas](../../../baseline/pipeline/reference/pychrono_10_deltas.md), "UPSTREAM
BUG in 10.0". Zero them on the censused materials, or census with `GetNumContacts()` plus a
geometric proximity test. Do NOT debounce it — the blink is every other step, so a debounce hides
a real re-contact just as effectively.

### `ChBody::GetContactForce()` is an impulse over dt, and reads ZERO on resting contacts

It returns the step's accumulated contact impulse divided by `dt` — a step-local quantity of an
iterative solver, not a force. In a soil contact example a body **provably resting on the ground** (8
contacts, never leaving it) reported exactly zero on **42 % of steps**, with a median of 88.7 N
against a 215.8 N static weight and a maximum of 12571 N. Never use it as a force, and never as
a contact test. Where the question is "is this body supported?", answer it geometrically —
the perpendicular clearance of the body's ground-facing corners — which is also the stricter
reading. (It is additionally only populated at all after
`sys.GetContactContainer().ComputeContactForces()`; that call fixes the plumbing, not the
statistic.)

## A contact-audit counter with NO body test cannot witness "object X never touches anything"

A plan whose objective is *"the limb stays attached and never touches the lamp or the
ground"* needs a witness that counts contacts **on the limb**. The obvious
implementation — a `ReportContactCallback` whose `OnReportContact` bumps a counter and
returns True — counts every manifold in the scene, including the ones the plan itself
requires: any fixed, collision-enabled prop resting on the ground slab contributes a
permanent manifold from step 1.

In a streetlight shadow example that cost a full solve+review iteration. A streetlamp standing on the slab
produced 4 resting slots on 7999 of 8000 steps, so the `W3_branch_free` gate
(`contacts == 0`) read FAIL while the limb was in fact 0.847 m clear of the lamp at its
closest sweep and 3.19 m above the ground at its lowest. The raw count was also
*unattributable*: the same unfiltered number was written to both `contacts_raw` and
`contacts_limb`, so the reviewer could not tell which pair was touching and had to
exonerate the physics indirectly, from the clearance and tip-height channels.

Resolve the contactables inside the callback and count only the pair you are gating:

```python
class LimbContactAudit(chrono.ReportContactCallback):
    def OnReportContact(self, pA, pB, plane, dist, eff_rad, force, torque, modA, modB, constraint_offset=None):
        a = chrono.CastToChBody(modA)
        b = chrono.CastToChBody(modB)
        names = {a.GetName() if a else "", b.GetName() if b else ""}
        if names & LIMB_BODY_NAMES:          # the twelve limb links, by name
            self.limb_slots += 1
        self.raw_slots += 1                  # keep the raw count in its OWN slot
        return True
```

Two rules fall out of this, and both are cheap:

- **Keep the scoped count and the raw count in separate channels.** The raw census is
  what lets the next reviewer *attribute* a manifold instead of guessing; print the
  worst pair by name (`[W3-PAIRS] ground <-> streetlamp  max slots in one step = 4`)
  so a nonzero raw count is self-explaining rather than alarming.
- **Write the witness's scope into the plan's channel text.** The streetlight shadow example's
  `W3_branch_free.channel` said "total contact count over the run" while the
  objective and `expected_contacts: 0` were limb-scoped. Read literally that bound is
  **unsatisfiable by construction** — the plan's own fixed lamp on the fixed slab
  guarantees a nonzero total. Both the physics reviewer and the code agent
  independently flagged the wording; say "contacts involving <subject>" in the channel
  text so the gate cannot be read into an impossible form.

Note the shape of the failure: `physics_checks.py` flagged the counter channel as
`TELEPORT(z=inf)`, which is a detector artifact on an integer count channel and reads
like a position blow-up. Neither the flag nor the FAIL was evidence of a physics
defect — the trajectory was byte-identical before and after the repair.


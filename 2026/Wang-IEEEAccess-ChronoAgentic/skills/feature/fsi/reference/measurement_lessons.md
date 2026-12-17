# Measurement Lessons

Read the sections linked from the skill entry point when relevant to the scene.
Bare skill-relative paths below retain their meaning relative to the skill directory.

### Report the PEAK of a flow statistic, not its last frame

A gravity-driven release accelerates, then decelerates once it hits something. Quoting the
final frame of a dam break understated the event by an order of magnitude and inverted the
claim: mean marker speed was **0.734 m/s at t = 0.10 s** (the peak) but **0.079 m/s at
t = 2.13 s**, after the bore had hit the far wall. Any claim of the form "moves rapidly" /
"speeds up" is about the peak and the rise to it; take `argmax` and print the ramp.

### `max(z)` measures the SPRAY, not the water

A violent entry throws a few dozen markers clear of the fluid, and they then sit at the top of
the computational domain for the rest of the run. `max(z)` over a radial bin therefore reports
the domain ceiling, not the crest — and since a single flying droplet lands in almost every bin,
**every** bin reports the same number and any comparison the scene exists to make disappears.
In a small-vs-large impactor comparison this made both wave fronts "reach 0.300 m" and their
crests differ by 1.33x when the true ratio was 7-9x.

Use the k-th highest marker in the bin, with k at least 3 and at least 1 % of the bin:

```python
def crest_of(zs):
    if len(zs) == 0: return np.nan
    k = max(3, int(0.01 * len(zs)))
    return float(np.sort(zs)[-k]) if len(zs) >= k else np.nan
```

**Scope k to the CROWN, not the pool.** The 1 % floor assumes the bin is roughly the
disturbance. Applied to a whole free-surface disc it silently inverts into a hard threshold on
crown WIDTH: in a drop impact example (12 mm drop into a 0.2 x 0.16 m basin) the disc held ~20.6 k markers, so
k = 1 % = ~206 demanded that the top ~29 % of the disc AREA rise 6 mm — a drip crown spans far
fewer columns, so the gate read 0.0047 m while a one-marker-per-2mm-column free-surface estimator
measured 0.0119 m on the same frame and the VLM saw a splash and rings at every impact. The
witness was ill-posed, not the physics (dispositioned `nonblocking_invalid`). Bin radially around
the impact point, or size k from the expected crown footprint, and always print a second
independent crest channel beside the gated one as the discriminator.

That needs a connected body of water to register. Related: size the computational domain so the
crown never reaches the ceiling — markers that touch it stay pinned there — and if it does, say
so, because the reported splash height is then a lower bound.

Also: the controller's post-run cleanup deletes `frames/*.npy` after assembling, so **re-measuring
offline is not possible after a render**. Get the statistics right in the physics-only pass.

## Two impact sites in ONE basin: a half-plane mask does not isolate their fields

Comparing two disturbances in the same tank (a boulder vs a pebble entry, two drops, two
impacts) is not a spatial problem — it is a CAUSAL one. A half-plane or per-side mask around
each entry point looks like isolation and is not: the other site's surface wave arrives at
`sqrt(g*h)` and enters the mask well inside the clip, after which both estimators measure the
same water and every "ratio" collapses toward 1.0.

A paired fluid impact example failed physics on exactly this. Entry points 0.72 m apart, radial bins running to
0.4375 m: the pebble's own ring reached 0.1125 m and decayed to a measured zero, then its
`R_thr` jumped to 0.4375 m at t = 0.734 s — 0.267 s after the BOULDER's entry, i.e. 0.36 m at
~1.3 m/s, matching `sqrt(g*h)` = 1.40 m/s. The spread ratio read 1.000 while the physics was
fine.

Gate each site over its own **causal clean window** instead:

```
w_clean_x = [t_e_x, min(t_e_x + <own-event span>, t_e_other + d_midline / sqrt(g*h) - <one capture frame>)]
```

and then:

- check the margin BOTH analytically at plan time and structurally at runtime, against the
  measured mid-line crossing — the paired fluid impact example's margin was 0.027 s, about 1.6 capture frames, so it
  is not something to assert by eye;
- add ABSOLUTE bounds beside the ratio (`R_thr_big >= …`, `R_thr_small <= …`). A ratio alone
  can degenerate to 1.0 and still "pass" a `>= 2.0` test only by luck of which way it broke;
- re-check every OTHER witness that shared the old window. The paired fluid impact example's W5 ("the pebble is not
  inert") had been silently PASSING on boulder-driven water; moved to the clean window it
  measured 2.287 mm instead of 6.582 mm — still passing, but for the first time on the
  pebble's own ring.

Watch what saturates the largest bin, too: a `R_thr` pinned at the outermost radius is usually
the BASIN EDGE (wall run-up), not a measurement, so any spread ratio built on it is a censored
lower bound and should be declared as one.

## A band-occupancy "strand" detector cannot see a broken strand

"One thick strand from the mouth to the dish" is a CONNECTIVITY claim, and a detector that asks
whether each 4 mm z-band holds one marker within 30 mm of the axis is trivially satisfied by a
conical mound abutting the mouth. In a viscous outflow example that statistic read 0.935 PASS on a run both the
VLM and the arrangement reviewer read as a scatter of droplets. Gate the property the objective
names: cluster the markers below the mouth plane at ~1.55 spacings (`cKDTree` +
`connected_components`) and bound the median component COUNT, the largest-component SHARE, and
the fraction of frames whose largest component REACHES the mouth exit plane. Those separated the
two media cleanly where the band test could not — 1 / 1.0000 / 1.00 on the accepted liquid run
against 27 / 0.9896 / 0.72 on the rejected paste. Set the bounds BETWEEN two measured
populations, and replay the new gate against a retained run it should fail before spending the
deliverable solve on it.

- `reference/vehicle_ford.md` — vehicle in SPH water (CRMTerrain ford: geometry, stability
  knobs, retry loop).
- `reference/rigid_bodies.md` — floating / cratering rigid bodies in SPH fluid & granular.


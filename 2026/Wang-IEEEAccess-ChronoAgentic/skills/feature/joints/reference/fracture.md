# Breakable rigid welds and seam stress

Read for an authorized rigid-fragment brittle-fracture model. This does not replace required FEA deformation, plasticity or continuum fracture.

Rigid fragments are for a shell that shatters: a glass, a cup, a plate, a window. A slender
member that snaps (a twig, stick, pencil, rod), even one that snaps without bending, is FEA
beams joined by a link released on the solved bending moment:
`skills/feature/fea/reference/penalty_and_fracture.md`, sections 3, 4 and 7.

## A breakable weld scored with ONE section modulus under-counts the real crack mode

Fracture built from `ChLinkMateFix` welds released by `SetBroken(True)` is the
standard way to smash a rigid shell. The seam stress is read from
`link.GetReaction2()` — and `Initialize(b1, b2)` places both frames at body1's pose,
so the wrench arrives in **body1's frame already**; no transform is needed, but you
must choose which panel is body1 deliberately (make the seam that panel's own end
face, one seam per panel, or the seam areas you derive will not match the plan's).

The trap is the bending term. The natural-looking criterion

```
sigma = |R.force|/A_seam + |R.torque|/(A_seam*Lc/6)      # A_seam = w*t, Lc = w
```

has denominator `w^2*t/6` — the section modulus for bending about the wall NORMAL,
which is the seam's **strong** axis. A thin wall cracks in **out-of-plane** bending,
modulus `w*t^2/6`. The ratio is exactly `w/t`. In a shell fracture example that was **5.4x to 13.8x
of under-counting on the dominant mode** (median 8.27), and it cost two iterations:
the vase landed and simply did not break (3 of 27 welds; 4 connected components), and
the obvious response — lowering `sigma_break` — is the wrong lever, because the
threshold is uniform while the error is mode-selective.

Charge each component to its own modulus, and combine:

```
sigma_n = |F·n|/A + |M·e_w|/Z_out + |M·e_t|/Z_in         # Z_out = w*t^2/6, Z_in = t*w^2/6
tau     = |F-(F·n)n|/A + 3|M·n|/(w*t^2)
sigma   = sigma_n/2 + sqrt((sigma_n/2)^2 + tau^2)        # Rankine max principal
```

Splitting the reaction force into its seam-normal and shear parts matters for the
same reason: charging `|R.force|` whole to `A_seam` is a second mode-selective
error hiding behind the first. After the fix the same geometry, same `sigma_break`
and same step went from 3 to **23 of 27 welds, 15 of them at the impact step**.

Two corollaries worth keeping. **Release must be a SUSTAINED criterion** — `sigma`
above threshold continuously for a `hold_time` of order 10 steps — never a per-step
maximum, or solver spikes shatter the assembly in mid-air. And **a weld criterion
whose numbers you cannot reproduce by hand is not grounded**: derive the seam areas
and both moduli offline from the literals and check them against the plan's committed
ranges before you run, exactly as you would an inertia tensor.

## A break that reads as the requested one

A viewer names a break from its pieces. A glass or a cup that shatters ends as many small
pieces spread over the floor: a dozen panels that come apart in place read as a cup broken
in half, so split the shell into a few dozen fragments of a few centimetres and let the
impact scatter them. Cut the shell both ways, around and up (4 to 6 rings of 6 to 8
panels), never into full-height staves: tall thin strips land as a heap of sticks, which a
viewer does not take for glass. Make the panels uneven (split some diagonally into
triangles, vary their heights), keep the curved wall so pieces rock and rest at angles
rather than all lying flat, and break the base into a few pieces too, not one intact
disc. A twig or rod that snaps ends as two pieces that visibly move apart,
fall or turn; pieces that stay where they were, behind whatever broke them, show no break.
Frame the place where it breaks, not the object that breaks it.

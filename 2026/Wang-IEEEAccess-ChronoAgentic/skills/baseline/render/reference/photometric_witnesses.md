# Photometric shadow witnesses

Read when scoring a shadow centroid against a spatially varying illumination field.
Detector changes still require the plan-bound replay gate.

## A shadow detector referenced to a global percentile is not attenuation-invariant

`reference = np.percentile(roi, 90)` with `weight = reference - roi` works only
while the unshadowed field is roughly uniform. Put a real `1/d^2` gradient across
the ROI and the single global scalar mis-weights the dim far end: in a streetlight shadow example the
measured blob centroid ran **backwards** above the mid sway angle (r = -0.9827
against the exact projection's +0.9994) and recovered 23.7% of the true travel.

Worse, `reference - roi` scales with any uniform brightness gain, so the centroid
is **invariant to exposure** — no lighting choice can repair it, and re-tuning
the rig to chase the number is the wrong fix.

Use a per-pixel baseline: `B` = the per-pixel running maximum of *linear* ROI
luma over captured frames (every ROI pixel is unshadowed at some point in the
sway), and `w = B - L`. The static field then cancels exactly, `w >= 0` by
construction, and the centroid decomposes as
`(sum(B*x) - sum(L*x)) / (sum(B) - sum(L))` — one running-max array plus two
scalars per frame, no frame buffering and no second pass. That recovered 101.5%
of the exact-projection truth and moved 1.25e-12 px under a uniform 3x brighter
field.

Validate a replacement detector against an **independently reconstructed exact
projection**, never against the number the retired detector used to print: the
streetlight shadow example's channel was already recovering only 28.5% of the truth and clamping for
21 of 137 frames at the point it was accepted.

When per-row output is no longer possible, mirror the two partial sums
(`blob_sum_x`, `blob_sum`) instead of the derived pixel value — with the
baseline scalars printed once, every frame's centroid stays exactly
reconstructable, so the channel becomes *more* replayable, not less.


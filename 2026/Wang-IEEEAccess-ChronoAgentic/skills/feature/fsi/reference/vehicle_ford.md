# fsi — vehicle ford (wading a wheeled vehicle through SPH water)

Part of the `fsi` skill — read before driving a vehicle through an SPH **water** pool
(CRMTerrain-coupled or `ChFsiProblemCartesian`). Distilled from
`history/av_multi_terrain_crossing` (Polaris) and `history/humvee_river_fording` (HMMWV).
Fording **granular** CRM soil is a different regime — see
`../../vehicle/terrain/reference/crm.md`.

## Layout — the ONLY stable regime is wading AT GRADE
Water box bottom at z=0, wheels rolling on a **rigid bed at z=0**, shallow water on top,
walled (BCE) sides `Z_NEG|Y_NEG|Y_POS` — both X sides OPEN so the vehicle drives
through; open-X edge water lands on the z=0 bed, retention ~95%.
Two layouts NaN **independent of fluid params** (verified across viscosity 0.05/0.5/1.0,
artificial_viscosity 0.1/0.2, and the full stable SPH block):
- **Recessed / dug-out floor** (basin below grade, water flush in a trench): NaNs or
  *violently explodes* mid-pool (vehicle ejected meters up, water hits the domain ceiling),
  with open-X or a closed tank alike. Never dig the floor.
- **Entering the water while still descending a ramp** (downward velocity at entry) NaNs at
  the pool edge. Insert a **level run-up** (~3 m flat at grade) between the ramp toe and the
  water so the vehicle enters horizontally.

The sunken-pool *look* comes from **raised surroundings, not a dug floor**: raise approaches
and side banks (RH ~0.4–0.7) with rigid ramps dropping to grade, set back a run-up from the
water. The vehicle ramps down, wades at grade, climbs out — reads as a recessed crossing.

**HARD RULE: water depth < wheel radius**, so the wheels still roll on the z=0 bed. HMMWV
(tire radius 0.467): depth 0.40 wades clean; ≥0.45 the wheels plane/float → NaN. Waterline
~hub-deep matches real fording footage anyway.

`viscosity = 1.0` is the demo-proven **water** value (30 reads honey-thick, kills splash).
Know what it actually does: with `ViscosityMethod_ARTIFICIAL_*` (and consistent-discretization
off, the config above) `FluidProperties.viscosity` NEVER enters the momentum equation — the
dissipation is 100% `artificial_viscosity·h·Cs` (verified in `SphForceWCSPH.cu`: `mu0` appears
only in the `LAMINAR` branch and the consistent-discretization path). So do not "fix" it to the
real 0.001 Pa·s (a no-op), and do not switch to `LAMINAR` to make it act — that removes the
impact stabilization this scenario needs (the α=0.2 floor). **α is the dissipation knob; μ is
documentation** in this regime.

## Spacing floor ≈ 0.06 — the wheel-bed lubrication pinch
Fine spacing (0.02) NaNs (`SphFluidDynamics.cu "A particle density is NaN"`, SIGABRT) even
with a solver config that is rock-stable for an object drop into still water. Root cause: a
rotating wheel closing on the coplanar bed pinches fluid in a gap only 1–2 particle layers
thick → over-compression (ρ +28%) + jetting (fluid speed 41 m/s ≫ the `max_velocity` cap).
The actual CUDA abort is particle **isolation**, not compression: an ejected particle with
zero neighbors prints `sum_mW=0.000000, sum_W=0.000000` → ρ = 0/0 = NaN. Crash timing is
stochastic (GPU atomic-sum ordering), anywhere from water entry onward.

Levers that do **NOT** cure it (all tried at 0.02): smaller pool (fewer particles, same
crash), slower wade (only delays it), shallower water (the pinch is geometric at the bed),
and dropping the floor BCE below the rigid bed (z=−0.10, 5 layers — ejection is at the
wheel–fluid interface, floor depth irrelevant). Only two things work: **coarser spacing**
(0.06 smears the gap over the kernel — this is the resolution floor set by the wheel–bed
coupling, not an arbitrary choice) or much higher artificial_viscosity (≫0.2, changes the
physics). Corollary: **extending the pool longitudinally requires coarsening spacing in
step** — the tripled pool was waded clean only after coarsening to spacing 0.08 (bounded
particle count AND more stability margin).

## Integration scheme & determinism
- **RK2 only.** `IntegrationScheme_IMPLICIT_SPH` is *fatal* for a free surface: it NaNs at
  the settling pool's surface before the vehicle even reaches the water, even at coarse
  spacing (every Chrono free-surface water demo uses RK2; IMPLICIT_SPH serves only the
  closed, no-free-surface Couette flow). Worse, it does **not self-abort** — it spins
  forever spewing `velocity is NAN`, flooding tens of GB of log.
- `num_proximity_search_steps = 1` (+ `use_consistent_*_discretization = False`) makes the
  run **deterministic** — load-bearing for reproducing a proven-stable wade.
- `artificial_viscosity` floor is **0.2**: 0.15/0.1 (and `xsph_eps 0.8`) NaN at the
  water-entry impact.
- The water contact is *marginally* stable and deterministically sensitive to the exact
  approach: perturbing run-up length, waypoints, or entry speed can flip a stable run to a
  NaN at the pool edge. Once a (waypoints, run-up, speed, depth) combo is proven, treat it
  as LOAD-BEARING — tune the look via render params and the post-water brake only.

## Always wrap a wade in a blow-up early-stop
Divergence does not stop the sim. Probe the fluid positions every ~0.2 s of sim time and
break on non-finite **or huge-but-finite** values (post-blow-up garbage is finite, ~1e19):

```python
P = fluid_xyz()                       # fluid markers only (slice off BCE)
if not np.isfinite(P).all() or np.abs(P).max() > 1e4:
    break                             # blow-up: stop in seconds, not hours
```

Separate gotcha the guard misses: a lone particle drifting to the hash-grid edge kills the
run with CUDA `[calcHashD] index … out of min boundary` while every value is still finite.
All prior frames are already saved — just trim.

## Diagnosing an unstable wade — per-particle telemetry
`GetFluidSystemSPH().GetParticleFluidProperties()` (**`.x` = density ρ, rest 1000**) +
`GetParticleVelocities()` / `GetParticleAccelerations()`. For each extreme particle log its
distance to the nearest wheel spindle (`dW`) and height above the bed (`zbed`). A wheel–bed
pinch shows every divergence at `dW ≈ tire radius` (wheel bottom) and `zbed ≈ 0`, nothing at
the free surface or mid-column. Start logging **before** water entry — the crash is
stochastic and can fire immediately.

## Path-follower exit: the phantom launch, and trimming it
Near the path end the `ChPathFollowerDriver` lookahead runs **past the last waypoint** →
bad steering/throttle → the vehicle veers and *launches* (chassis meters into the air, SPH
ejected). Mitigate: once past the crest stop following — override
`di.m_throttle = 0; di.m_braking ≈ 0.4; di.m_steering = 0` for a straight coast-to-stop.
The override does not always fully kill it; the launch happens well past the pool, so the
wade/exit frames stay clean. **Trim**: keep up to the last frame with chassis z below ~0.5
and forward motion (|Δx| > 0), delete the rest.

## Decouple the sim from the render
The per-frame surface render (see `rendering.md`) costs far more than the sim, so a mid-sim
NaN must never waste a render. Run the sim in capture-only mode
(`scripts/media/fsi_av_render.py::render(do_render=False)`) saving snapshots as they are computed
(`frames/*.npy` + `render_params.json` **per frame**, so pre-crash frames survive); retry
the cheap sim until clean, then render the one good capture (`render_all`). A partial
capture from a crashed run can still be rendered — the voxel fluid mode is robust to
ejected/isolated particles.

## Worked example
`history/humvee_river_fording/iteration_001` — HMMWV (2573 kg, tire radius 0.467) wading a
wide flat at-grade pool: depth 0.40, spacing 0.08, level run-up 3.0, target speed 2.0,
~54k particles. Stable on the first try — the at-grade recipe generalized unchanged from
the Polaris ford (`history/av_multi_terrain_crossing`, ~4× lighter, depth 0.20) to a 2×
deeper wade; coarse spacing is the lever. The wade throws a real bow wave (mid-wade water
piles +0.56 m over the still surface). The same dir also shows the recessed-crossing
variant (RH=0.70 raised surroundings, still a z=0 bed).

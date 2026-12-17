# fea — the end of a vehicle crushed in a crash

Read when a car, van or truck runs into a barrier, a wall or another vehicle and its
struck end must be seen to crumple. [`crush_zone.py`](crush_zone.py) is a `simulation.py`
that runs as it is: a 1550 kg sedan at 8 m/s into a fixed concrete barrier.

This is not FEA. The front of the car is one crush zone described by a single number, the
length it has lost. What that buys and what it costs:

| | Crush zone (this page) | Shell or solid FEA of the front end |
|---|---|---|
| Solved | crush length, force, deceleration, rebound | the same, and the shape of every fold |
| Folds in the picture | drawn from the crush length | solved |
| One solve of 2 s | under 1 s | hours, and the shells cannot yield (below) |

Shells cannot do this here, for two reasons that were measured on a steel tube (0.3 m
across, 0.6 m long, 2 mm wall, ANCF shells) crushed end-on by 1500 kg at 8 m/s, tied to the
mass with no contact anywhere:

- Chrono's shells are elastic. `ChMaterialShellANCF` has no yield, and
  `ChPlasticityReissner` and `ChPlasticityKirchhoff` are interfaces with no yield law in
  Chrono 10. The elastic steel tube does not fold: it stops the mass in 4 mm with a peak
  force of 20 MN, forty times the force at which real sheet steel yields.
- A tube soft enough to buckle (a hundredth of steel's modulus) diverges as it collapses
  with `ChTimestepperEulerImplicitLinearized` at steps from 5e-5 to 2e-6 s and with
  `ChTimestepperEulerImplicit`. Only `ChTimestepperHHT` on a 32 x 48 mesh followed the
  collapse, at 10 s of solving per millisecond of motion, and the tube is still elastic,
  so it would spring back.

Use the crush zone for a crumpling vehicle.

## The model

The struck end of the car has no collision shape. Each step the script measures `depth`,
how far the nose of the uncrushed car would stand inside the obstacle, and pushes the car
back with the force of an elastic, then yielding, structure:

```python
depth = max(0.0, car.GetFrameRefToAbs().GetPos().x + nose - barrier_face)
folded = max(folded, (stiffness * depth - yield_force) / (stiffness + hardening))
force = max(0.0, stiffness * (depth - folded))
car.EmptyAccumulator(push)
car.AccumulateForce(push, chrono.ChVector3d(-force, 0, 0), car.GetPos(), False)
```

`folded` is the crush that stays when the load is gone. The work it takes is
`yield_force * folded + hardening * folded**2 / 2`, which the solve matches to the
kinetic energy the car and its spinning wheels lose (within 1% in the reference). Choose the numbers from that:

- `yield_force`: the mean deceleration you want times the mass. Cars in a barrier test
  decelerate at 10 to 30 g.
- `hardening`: how much the force rises over the crush; a fifth to a half of
  `yield_force` per metre keeps the deceleration nearly flat.
- `stiffness`: sets the rebound. The elastic energy given back is
  `force**2 / (2 * stiffness)`; 3e7 N/m returns the reference car at 0.7 m/s from 8 m/s.

Against a body that can move, apply the opposite force to it at the same point.

Measured on the reference (yield 100 kN, hardening 120 kN/m, zone 0.66 m long):

| Speed | Crush that stays | Peak force | Peak deceleration | Rebound |
|---|---|---|---|---|
| 4 m/s | 0.12 m | 115 kN | 7.5 g | 0.5 m/s |
| 8 m/s | 0.42 m | 151 kN | 9.9 g | 0.7 m/s |
| 11 m/s | 0.68 m | 182 kN | 12 g | 0.8 m/s |

At 11 m/s the zone is used up: the front tyres reach the barrier and stop the car. A
faster car needs a larger `yield_force`, or the crush must end at what stands behind the
zone (the engine, the wheels) with a second, much stiffer stage.

## Showing it

```python
rec.crumple(car, (1, 0, 0), zone_start, nose, lambda: max(depth, folded))
```

`car` is the rigid body that carries the mesh, `(1, 0, 0)` the direction of its struck
end in the frame its shapes are drawn in, and `zone_start` to `nose` the stretch of the
body that crumples, in metres along that direction. The last argument is read at the
camera rate and returns the length lost so far: `depth` while the car is pressed against
the obstacle, `folded` after it has come away.

Blender then draws the body's mesh with that length taken out of the zone, its skin
folded in three sharp creases, as high as a strip of the zone's length rises when its ends
come that much closer, and the top of the zone (along `up`, default `(0, 0, 1)` in the
body's frame) buckled up into a ridge, as a crushed bonnet does. The body behind
`zone_start` keeps its shape.

- Keep the wheels, and anything else that must not be squashed, behind `zone_start`.
- The mesh needs vertices in the zone to fold: the Chrono sedan has 2000 in its last
  half metre. A box of eight corners only gets shorter.
- At most 90% of the zone is taken out of the picture.
- The Chrono camera draws the body whole; only the Blender render shows the crush.
- A crush must read in still frames of the whole car. 0.42 m off a 4.9 m sedan (8 m/s) is
  under a tenth of its length and passes for an intact car from a camera that frames the
  approach; 10 to 11 m/s takes 0.6 to 0.7 m. Start the zone at the front axle so the
  bonnet is in it.
- A side view does not show a crush: the crushed nose sits against the barrier and reads
  as a short car (a 0.52 m crush filmed side-on failed both checks a grader made of it).
  Film the struck end from a front three-quarter view, from the side of the car away from
  the barrier's length, a little above bonnet height, close enough that the bonnet and
  the barrier's face fill a third of the picture or more, and hold the crushed car still
  in view for the last third of the video.
- The abrupt stop is graded from the same stills, so they must show the car moving and
  then not moving. Time the impact at about three eighths of the video: the first three
  graded frames (`floor(i * N / 8)` of `N`) show the car at clearly different places on
  its way in, the car a car-length or more from the barrier in the first, and every frame
  after the impact shows it in the same place against the barrier. A car already at the
  barrier by the second or third frame leaves nothing to show it was moving.
- Write the crush, the force and the car's speed to `data/`, and say in the summary
  that the folds are drawn from the solved crush length.

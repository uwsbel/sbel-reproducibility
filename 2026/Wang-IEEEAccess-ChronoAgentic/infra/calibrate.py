"""Measure what PyChrono's contact settings do, once, so the builder can look it up.

    python -m infra.calibrate            writes infra/maps/contact.json

A restitution of 0.6 does not return 60% of the speed, and a rolling friction of 0.05 does
not say how far a ball rolls: the result depends on the contact system and the time step.
Each table here is a sweep of one small scene over the setting, the system and the step,
keeping what was measured. `infra.advise` reads the tables.
"""
import itertools
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

MAPS = Path(__file__).resolve().parent / 'maps'
SYSTEMS = ('nsc', 'smc')
STEPS = (1e-4, 5e-4, 1e-3, 2e-3, 5e-3)
G = 9.81


START = -50.0        # where a rolling or sliding body starts on the floor, m


def _system(kind, friction=0.6, restitution=0.0, rolling=0.0, young=None):
    import pychrono as chrono
    system = chrono.ChSystemNSC() if kind == 'nsc' else chrono.ChSystemSMC()
    system.SetCollisionSystemType(chrono.ChCollisionSystem.Type_BULLET)
    system.SetGravitationalAcceleration(chrono.ChVector3d(0, 0, -G))
    material = chrono.ChContactMaterialNSC() if kind == 'nsc' else chrono.ChContactMaterialSMC()
    material.SetFriction(friction)
    material.SetRestitution(restitution)
    material.SetRollingFriction(rolling)
    if young:
        material.SetYoungModulus(young)
    # Centred on the origin: Bullet loses the contact on a long box whose centre is far away.
    floor = chrono.ChBodyEasyBox(120, 4, 1, 1000, False, True, material)
    floor.SetPos(chrono.ChVector3d(0, 0, -0.5))
    floor.SetFixed(True)
    system.Add(floor)
    return chrono, system, material


PHASES = 6           # drops from heights a fraction of a step's travel apart


def bounce(case):
    """A ball dropped on a floor: the speed it leaves with over the speed it arrives with.

    Whether the non-smooth contact bounces at all depends on where in a step the ball
    arrives, so each case is dropped from several heights less than a millimetre apart;
    `returned` is the middle result, `least` and `most` the spread. `sinks` is the deepest
    the ball went into the floor, as a share of its radius.
    """
    kind, step, restitution, speed, young = case
    radius, height = 0.1, speed ** 2 / (2 * G)
    ratios, deepest = [], 0.0
    for phase in range(PHASES):
        chrono, system, material = _system(kind, restitution=restitution, young=young)
        ball = chrono.ChBodyEasySphere(radius, 1000, False, True, material)
        start = height + speed * step * phase / PHASES
        ball.SetPos(chrono.ChVector3d(0, 0, radius + start))
        system.Add(ball)
        gaps = []
        while system.GetChTime() < 2 * math.sqrt(2 * start / G) + 0.4:
            system.DoStepDynamics(step)
            gaps.append(ball.GetPos().z - radius)
        lowest = min(range(len(gaps)), key=gaps.__getitem__)
        after = max(gaps[lowest:])
        ratios.append(math.sqrt(after / start) if 0 < after < 100 else (0.0 if after <= 0 else float('inf')))
        deepest = max(deepest, -gaps[lowest] / radius)
    ratios.sort()
    return {'system': kind, 'step': step, 'restitution': restitution, 'speed': speed, 'young': young,
            'returned': round(ratios[len(ratios) // 2], 3), 'least': round(ratios[0], 3),
            'most': round(ratios[-1], 3), 'sinks': round(deepest, 3)}


def roll(case):
    """A ball rolling on a floor: how fast it slows down."""
    kind, step, rolling, radius, speed = case
    chrono, system, material = _system(kind, rolling=rolling)
    ball = chrono.ChBodyEasySphere(radius, 1000, False, True, material)
    ball.SetPos(chrono.ChVector3d(START, 0, radius))
    ball.SetPosDt(chrono.ChVector3d(speed, 0, 0))
    ball.SetAngVelParent(chrono.ChVector3d(0, speed / radius, 0))
    system.Add(ball)
    return {'system': kind, 'step': step, 'rolling_friction': rolling, 'radius': radius, 'speed': speed,
            **_slowing(system, ball, step, speed)}


def slide(case):
    """A box sliding on a floor: how fast it slows down."""
    kind, step, friction, speed = case
    chrono, system, material = _system(kind, friction=friction)
    box = chrono.ChBodyEasyBox(0.4, 0.4, 0.2, 500, False, True, material)
    box.SetPos(chrono.ChVector3d(START, 0, 0.1))
    box.SetPosDt(chrono.ChVector3d(speed, 0, 0))
    system.Add(box)
    return {'system': kind, 'step': step, 'friction': friction, 'speed': speed,
            **_slowing(system, box, step, speed)}


def _slowing(system, body, step, speed, limit=12.0):
    """The mean deceleration until the body stops and how far it went; or, when it is still
    moving after `limit` seconds, the deceleration so far."""
    while system.GetChTime() < limit and body.GetPosDt().x > 0.01 * speed:
        system.DoStepDynamics(step)
    if body.GetPosDt().x > 0.01 * speed:
        return {'deceleration': round(max(speed - body.GetPosDt().x, 0.0) / system.GetChTime(), 4),
                'stops_after': None}
    went = body.GetPos().x - START
    return {'deceleration': round(speed ** 2 / (2 * went), 4), 'stops_after': round(went, 3)}


SWEEPS = {
    'bounce': (bounce, [(kind, step, restitution, speed, young)
                        for kind in SYSTEMS for step in STEPS
                        for restitution in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
                        for speed in (1.0, 3.0, 6.0)
                        for young in ((None,) if kind == 'nsc' else (2e5, 2e6, 2e7))]),   # 2e5 is the default
    'roll': (roll, itertools.product(SYSTEMS, STEPS,
                                     (0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05),
                                     (0.03, 0.05, 0.1, 0.2, 0.3), (1.0, 2.0, 4.0, 8.0))),
    'slide': (slide, itertools.product(SYSTEMS, STEPS, (0.05, 0.1, 0.2, 0.4, 0.6, 0.9),
                                       (1.0, 4.0))),
}


def main():
    import pychrono as chrono
    tables = {}
    with ProcessPoolExecutor(8) as pool:
        for name, (measure, cases) in SWEEPS.items():
            tables[name] = list(pool.map(measure, list(cases), chunksize=4))
            print(name, len(tables[name]), 'cases', flush=True)
    MAPS.mkdir(exist_ok=True)
    made = {'pychrono': getattr(chrono, '__version__', '10.0'), 'gravity': G, **tables}
    (MAPS / 'contact.json').write_text(json.dumps(made, indent=0) + '\n')


if __name__ == '__main__':
    main()

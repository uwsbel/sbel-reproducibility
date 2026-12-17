"""Look up what a contact setting does, in the tables `infra.calibrate` measured.

    ./advise bounce 0.6 3.0         the restitution that returns 60% of the speed of a body
                                    arriving at 3 m/s (a drop from h arrives at sqrt(2 g h))
    ./advise roll 0.11 3.0 6.0      the rolling friction that stops a ball of radius 0.11 m
                                    rolling at 3 m/s after 6 m
    ./advise slide 2.0 1.5          the friction that stops a body sliding at 2 m/s after 1.5 m

The answer is for the contact system and the time step of the script in the workspace,
because both change it. Where the tables hold no measurement, it says so: nothing is
extrapolated.
"""
import json
import math
import re
from pathlib import Path

TABLES = Path(__file__).resolve().parent / 'maps' / 'contact.json'
DEPENDABLE = 0.05        # a setting whose results differ by more than this between runs is not one
NEAR = 1.83              # a tabulated radius or speed stands for values within this factor of it


class NoData(Exception):
    """The tables do not cover what was asked."""


def script(directory):
    """The contact system and time step of the workspace's script."""
    directory = Path(directory)
    source = (directory / 'simulation.py').read_text()
    system = 'smc' if re.search(r'\bChSystemSMC\b', source) else 'nsc'
    return system, float(json.loads((directory / 'spec.json').read_text())['time_step'])


def bracket(values, wanted, what):
    """The tabulated values on either side of `wanted` (one value when it is tabulated)."""
    values = sorted(set(values))
    if not values[0] * 0.999 <= wanted <= values[-1] * 1.001:
        raise NoData(f'no measurement for a {what} of {wanted:g}: the tables cover {values[0]:g} to '
                     f'{values[-1]:g}')
    below = max(v for v in values if v <= wanted * 1.001)
    above = min(v for v in values if v >= wanted * 0.999)
    return sorted({below, above})


def nearest(values, wanted, what):
    best = min(set(values), key=lambda v: abs(math.log(v / wanted)))
    if not 1 / NEAR <= best / wanted <= NEAR:
        raise NoData(f'no measurement near a {what} of {wanted:g}: the tables hold '
                     + ', '.join(f'{v:g}' for v in sorted(set(values))))
    return best


def crossing(points, wanted, log=False):
    """Where a rising table of (setting, result) reaches `wanted`, between two of its rows."""
    for (s0, r0), (s1, r1) in zip(points, points[1:]):
        if r0 <= wanted <= r1 and r1 > r0:
            share = (wanted - r0) / (r1 - r0)
            if log and s0 > 0 and r0 > 0:
                share = math.log(wanted / r0) / math.log(r1 / r0)
                return s0 * (s1 / s0) ** share
            return s0 + share * (s1 - s0)
    return None


def _bounce_rows(table, system, step, young, speed):
    """Per restitution setting: (setting, share returned, least, most, sinks)."""
    return sorted((r['restitution'], r['returned'], r['least'], r['most'], r['sinks']) for r in table
                  if (r['system'], r['step'], r['young'], r['speed']) == (system, step, young, speed))


def _bounce_answer(rows, wanted):
    """The setting that returns `wanted`, between two neighbouring settings that are both steady."""
    for low, high in zip(rows, rows[1:]):
        if low[1] <= wanted <= high[1] and high[1] > low[1]:
            if max(low[3] - low[2], high[3] - high[2]) > DEPENDABLE:
                return None, low if low[3] - low[2] > high[3] - high[2] else high
            return low[0] + (wanted - low[1]) / (high[1] - low[1]) * (high[0] - low[0]), None
    return None, None


def bounce(system, step, wanted, speed, tables):
    if not 0 <= wanted <= 1:
        raise NoData('the share of the speed returned is between 0 and 1 (a height ratio of 0.36 is 0.6)')
    table = tables['bounce']
    near_speed = nearest([r['speed'] for r in table], speed, 'speed')
    lines = [f'A bounce that returns {wanted:g} of the arriving speed, {wanted ** 2:.2f} of the drop height:']
    for at in bracket([r['step'] for r in table], step, 'time step'):
        lines.append(f'\nMeasured at a step of {at:g} s (yours is {step:g} s), arriving at {near_speed:g} '
                     f'm/s:')
        for kind, young in (('nsc', None), ('smc', 2e5), ('smc', 2e6), ('smc', 2e7)):
            rows = _bounce_rows(table, kind, at, young, near_speed)
            name = 'ChSystemNSC' if kind == 'nsc' else f'ChSystemSMC, Young modulus {young:g}'
            name += (' (the default)' if young == 2e5 else '') + (' [your system]' if kind == system else '')
            setting, erratic = _bounce_answer(rows, wanted)
            if setting is not None:
                sinks = max(row[4] for row in rows if abs(row[0] - setting) <= 0.1)
                lines.append(f'- {name}: SetRestitution({setting:.2f}) on both materials. The ball '
                             f'sinks up to '
                             f'{sinks:.0%} of its radius into the floor.')
            elif erratic:
                lines.append(f'- {name}: no dependable setting. Restitution {erratic[0]:g} returned between '
                             f'{erratic[2]:.2f} and {erratic[3]:.2f} of the speed for drops less than '
                             f'a millimetre '
                             f'apart.')
            else:
                lines.append(f'- {name}: no setting returns {wanted:g}; the settings return '
                             f'{min(row[1] for row in rows):.2f} to {max(row[1] for row in rows):.2f}.')
    return '\n'.join(lines)


def _between(value, xs, x, ys, y):
    """`value(x, y)` between its tabulated corners, on logarithmic axes."""
    def along(points, at):
        (a, fa), (b, fb) = points[0], points[-1]
        if a == b or min(fa, fb) <= 0:
            return fa
        return fa * (fb / fa) ** (math.log(at / a) / math.log(b / a))
    return along([(u, along([(v, value(u, v)) for v in ys], y)) for u in xs], x)


def roll(system, step, radius, speed, stop, tables):
    table, wanted = tables['roll'], speed ** 2 / (2 * stop)
    lines = [f'A ball of radius {radius:g} m rolling at {speed:g} m/s that stops after {stop:g} m slows down '
             f'at {wanted:.3g} m/s^2.']
    if system == 'smc':
        most = max(r['deceleration'] for r in table if r['system'] == 'smc')
        lines.append(f'Your script uses ChSystemSMC, where SetRollingFriction changes nothing: the largest '
                     f'slowing measured over every setting was {most:.2f} m/s^2. Use ChSystemNSC for a ball '
                     f'that must roll to a stop; the values below are for it.')
    radii = bracket([r['radius'] for r in table], radius, 'radius')
    speeds = bracket([r['speed'] for r in table], speed, 'speed')
    lines.append('Measured in ChSystemNSC, between balls of radius ' + ' and '.join(f'{v:g}' for v in radii)
                 + ' m at ' + ' and '.join(f'{v:g}' for v in speeds) + ' m/s:')
    for at in bracket([r['step'] for r in table], step, 'time step'):
        found = {(r['rolling_friction'], r['radius'], r['speed']): r['deceleration'] for r in table
                 if (r['system'], r['step']) == ('nsc', at)}
        rows = [(setting, _between(lambda r, v: found[setting, r, v], radii, radius, speeds, speed))
                for setting in sorted({key[0] for key in found})]
        rising = [rows[0]]
        for row in rows[1:]:                    # beyond the largest value the ball slides instead of rolling
            if row[1] <= rising[-1][1]:
                break
            rising.append(row)
        setting = crossing(rising[1:], wanted, log=True)
        if setting is None:
            lines.append(f'- step {at:g} s: no setting. The tables reach {rising[1][1]:.3g} to '
                         f'{rising[-1][1]:.3g} m/s^2 (rolling friction {rising[1][0]:g} to '
                         f'{rising[-1][0]:g}).')
        else:
            lines.append(f'- step {at:g} s: SetRollingFriction({setting:.3g}) on both materials.')
    lines.append('The same rolling friction slows a ball two to five times more at a small step than at a '
                 'large one, so choose the time step first and do not change it afterwards. Fresh solves '
                 'stopped within 4% of the distance asked for in four cases of five and 17% short in the '
                 'fifth: leave room for that in the distance you choose.')
    return '\n'.join(lines)


def slide(system, step, speed, stop, tables):
    wanted = speed ** 2 / (2 * stop)
    friction = wanted / tables['gravity']
    ratios = [r['deceleration'] / (r['friction'] * tables['gravity']) for r in tables['slide']]
    lines = [f'A body sliding at {speed:g} m/s that stops after {stop:g} m slows down at {wanted:.3g} m/s^2: '
             f'SetFriction({friction:.3f}) on both materials.',
             f'In both contact systems and at every step measured, a sliding body slowed at '
             f'{min(ratios):.2f} to '
             f'{max(ratios):.2f} of friction x g.']
    if friction > 1.0:
        lines.append('That is more friction than real surfaces have: the body is probably meant '
                     'to be stopped '
                     'by something else.')
    return '\n'.join(lines)


QUESTIONS = {'bounce': (bounce, 2), 'roll': (roll, 3), 'slide': (slide, 2)}


def answer(directory, what, numbers):
    """The text `./advise` prints."""
    ask, count = QUESTIONS[what]
    if len(numbers) != count:
        return __doc__.split('\n\n')[1]
    system, step = script(directory)
    try:
        return ask(system, step, *numbers, json.loads(TABLES.read_text()))
    except NoData as exc:
        return str(exc)

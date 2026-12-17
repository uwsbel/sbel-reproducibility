"""The contact tables and the command that reads them."""
import json
import re

import pytest

from infra import advise, calibrate, models


@pytest.fixture
def workspace(tmp_path):
    def made(system, step):
        (tmp_path / 'simulation.py').write_text(f'import pychrono as chrono\nsystem = chrono.{system}()\n')
        (tmp_path / 'spec.json').write_text(json.dumps({'time_step': step}))
        return tmp_path
    return made


def line(text, system):
    return next(row for row in text.splitlines() if row.startswith(f'- {system}'))


def test_a_bounce_is_dependable_in_the_smooth_system_and_not_in_the_non_smooth_one(workspace):
    said = advise.answer(workspace('ChSystemNSC', 1e-3), 'bounce', [0.6, 3.0])
    assert 'no dependable setting' in line(said, 'ChSystemNSC [your system]')
    stiff = line(said, 'ChSystemSMC, Young modulus 2e+07')
    setting = float(re.search(r'SetRestitution\(([\d.]+)\)', stiff).group(1))
    assert 0.5 < setting < 0.7


def test_rolling_friction_is_reported_as_doing_nothing_in_the_smooth_system(workspace):
    said = advise.answer(workspace('ChSystemSMC', 1e-3), 'roll', [0.11, 3.0, 6.0])
    assert 'SetRollingFriction changes nothing' in said and 'Use ChSystemNSC' in said


def test_nothing_is_answered_beyond_what_was_measured(workspace):
    assert advise.answer(workspace('ChSystemNSC', 1e-3), 'roll', [1.0, 3.0, 6.0]).startswith('no measurement')
    assert advise.answer(workspace('ChSystemNSC', 0.02), 'bounce', [0.6, 3.0]).startswith('no measurement')
    usage = advise.answer(workspace('ChSystemNSC', 1e-3), 'bounce', [0.6])
    assert usage.lstrip().startswith('./advise bounce')


def test_between_two_tabulated_steps_both_answers_are_given(workspace):
    said = advise.answer(workspace('ChSystemNSC', 1.5e-3), 'roll', [0.11, 3.0, 6.0])
    assert '- step 0.001 s: SetRollingFriction(' in said and '- step 0.002 s: SetRollingFriction(' in said


def test_the_advised_settings_do_what_was_asked_in_a_fresh_solve(workspace):
    """Cases in no table: a rolling ball and a sliding box stop where asked, a ball bounces as asked."""
    directory = workspace('ChSystemNSC', 1e-3)
    rolling = float(re.search(r'SetRollingFriction\(([\d.e-]+)\)',
                              advise.answer(directory, 'roll', [0.11, 3.0, 6.0])).group(1))
    assert calibrate.roll(('nsc', 1e-3, rolling, 0.11, 3.0))['stops_after'] == pytest.approx(6.0, rel=0.1)
    sliding = advise.answer(directory, 'slide', [2.0, 1.5])
    friction = float(re.search(r'SetFriction\(([\d.]+)\)', sliding).group(1))
    assert calibrate.slide(('nsc', 1e-3, friction, 2.0))['stops_after'] == pytest.approx(1.5, rel=0.05)
    said = line(advise.answer(directory, 'bounce', [0.6, 3.4]), 'ChSystemSMC, Young modulus 2e+07')
    restitution = float(re.search(r'SetRestitution\(([\d.]+)\)', said).group(1))
    again = calibrate.bounce(('smc', 1e-3, restitution, 3.4, 2e7))
    assert again['returned'] == pytest.approx(0.6, abs=0.05) and again['most'] - again['least'] < 0.05


def test_the_builder_has_the_command(tmp_path):
    made = models.make_workspace(tmp_path / 'w', 'render')
    assert (made / 'advise').stat().st_mode & 0o100 and 'Bash(./advise *)' in models.BUILDER_ALLOWED

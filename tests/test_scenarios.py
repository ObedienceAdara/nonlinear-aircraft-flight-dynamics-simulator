import numpy as np
import pytest

import main
from aircraft6dof.state import ControlInput


def test_named_scenarios_are_registered_with_distinct_durations():
    assert set(main.SCENARIO_CONFIGS) == {
        "trim-hold", "longitudinal-doublet", "lateral-pulse",
        "gust-response", "combined-demo", "closed-loop-altitude-hold", "closed-loop-waypoint",
    }
    assert main.SCENARIO_CONFIGS["trim-hold"]["duration_s"] == 20.0
    assert main.SCENARIO_CONFIGS["longitudinal-doublet"]["duration_s"] == 40.0
    assert main.SCENARIO_CONFIGS["lateral-pulse"]["duration_s"] == 20.0


def test_trim_hold_and_gust_response_hold_the_trim_controls():
    baseline = ControlInput(aileron=0.01, elevator=-0.02, rudder=0.03, throttle=0.45)
    assert main.scenario_controls("trim-hold", 8.0, baseline) == baseline
    assert main.scenario_controls("gust-response", 18.0, baseline) == baseline


def test_longitudinal_doublet_is_a_one_degree_elevator_doublet_about_trim():
    baseline = ControlInput(aileron=0.01, elevator=-0.02, rudder=0.03, throttle=0.45)
    positive = main.scenario_controls("longitudinal-doublet", 1.5, baseline)
    negative = main.scenario_controls("longitudinal-doublet", 2.5, baseline)
    rest = main.scenario_controls("longitudinal-doublet", 3.5, baseline)
    assert positive.elevator == pytest.approx(baseline.elevator + np.deg2rad(1.0))
    assert negative.elevator == pytest.approx(baseline.elevator - np.deg2rad(1.0))
    assert rest.elevator == pytest.approx(baseline.elevator)
    assert positive.aileron == baseline.aileron and positive.rudder == baseline.rudder


def test_lateral_pulse_changes_only_aileron_and_returns_to_trim():
    baseline = ControlInput(aileron=0.01, elevator=-0.02, rudder=0.03, throttle=0.45)
    pulse = main.scenario_controls("lateral-pulse", 2.0, baseline)
    rest = main.scenario_controls("lateral-pulse", 3.0, baseline)
    assert pulse.aileron == pytest.approx(baseline.aileron + np.deg2rad(1.0))
    assert pulse.elevator == baseline.elevator and pulse.rudder == baseline.rudder
    assert rest == baseline


def test_still_air_scenarios_have_zero_wind_and_gust_derivatives():
    env = main.scenario_environment("longitudinal-doublet", 12.0)
    np.testing.assert_allclose(env.wind_ned_m_s, np.zeros(3))
    np.testing.assert_allclose(env.gust_ned_m_s, np.zeros(3))
    np.testing.assert_allclose(env.wind_dot_ned_m_s2, np.zeros(3))
    np.testing.assert_allclose(env.gust_dot_ned_m_s2, np.zeros(3))


def test_gust_scenario_provides_consistent_velocity_and_derivative():
    t = 13.0
    env = main.scenario_environment("gust-response", t)
    h = 1e-5
    plus = main.scenario_environment("gust-response", t + h).gust_ned_m_s
    minus = main.scenario_environment("gust-response", t - h).gust_ned_m_s
    numeric = (plus - minus) / (2.0 * h)
    np.testing.assert_allclose(env.gust_dot_ned_m_s2, numeric, rtol=1e-7, atol=1e-8)


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError, match="unknown scenario"):
        main.scenario_environment("made-up", 0.0)

import numpy as np

from aircraft6dof import (
    AircraftState,
    CascadedFlightController,
    ControlInput,
    Environment,
    FixedGuidance,
    Waypoint,
    WaypointGuidance,
)
from aircraft6dof.mathutils import quat_from_euler321
from aircraft6dof.simulation import SimulationGuardConfig, Simulator
from aircraft6dof.trim import TrimCondition, trim
from main import build_aircraft, still_air_environment


def _trimmed_case():
    aircraft = build_aircraft()
    environment = still_air_environment(0.0)
    condition = TrimCondition(airspeed_m_s=55.0, altitude_m=1000.0)
    result = trim(aircraft, environment, condition)
    return aircraft, environment, result


def test_cascaded_controller_is_trim_consistent_and_commands_correct_directions():
    _, environment, trim_result = _trimmed_case()
    controller = CascadedFlightController(
        trim_result.controls, trim_result.euler_rad
    )
    reference = {
        "altitude_m": 1000.0,
        "airspeed_m_s": 55.0,
        "course_rad": 0.0,
    }
    at_trim = controller(trim_result.state, reference, environment, 0.0, 0.02)
    np.testing.assert_allclose(at_trim.elevator, trim_result.controls.elevator, atol=1e-8)
    np.testing.assert_allclose(at_trim.aileron, trim_result.controls.aileron, atol=1e-8)
    np.testing.assert_allclose(at_trim.rudder, trim_result.controls.rudder, atol=1e-8)
    np.testing.assert_allclose(at_trim.throttle, trim_result.controls.throttle, atol=1e-8)

    controller.reset()
    changed = dict(reference, altitude_m=1020.0, course_rad=0.15)
    command = controller(trim_result.state, changed, environment, 0.0, 0.02)
    assert command.elevator < trim_result.controls.elevator
    assert command.aileron > trim_result.controls.aileron
    assert 0.0 <= command.throttle <= 1.0
    assert abs(command.elevator) <= np.deg2rad(25.0)
    assert abs(command.aileron) <= np.deg2rad(25.0)
    assert abs(command.rudder) <= np.deg2rad(25.0)


def test_waypoint_guidance_generates_course_altitude_and_advances_waypoints():
    guidance = WaypointGuidance(
        [
            Waypoint(0.0, 0.0, 1000.0, 55.0),
            Waypoint(100.0, 0.0, 1010.0, 55.0),
            Waypoint(200.0, 100.0, 1020.0, 52.0),
        ],
        acceptance_radius_m=10.0,
        lookahead_distance_m=30.0,
    )
    state = AircraftState(
        np.array([0.0, 0.0, -1000.0]),
        np.array([55.0, 0.0, 0.0]),
        np.zeros(3),
        quat_from_euler321(0.0, 0.0, 0.0),
    )
    first = guidance(state, 0.0)
    assert first["waypoint_index"] == 1.0
    np.testing.assert_allclose(first["course_rad"], 0.0, atol=1e-12)
    assert 1000.0 <= first["altitude_m"] <= 1010.0

    state.position_ned_m[:2] = [100.0, 0.0]
    second = guidance(state, 1.0)
    assert second["waypoint_index"] == 2.0
    assert second["course_rad"] > 0.0

    state.position_ned_m[:2] = [200.0, 100.0]
    final = guidance(state, 2.0)
    assert final["route_complete"] == 1.0


class _StationaryAircraft:
    def __init__(self):
        self.derivative_calls = 0

    def derivative(self, state, controls, environment):
        self.derivative_calls += 1
        return AircraftState(
            np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(4)
        )


def test_simulator_samples_feedback_once_per_interval_and_records_reference():
    aircraft = _StationaryAircraft()
    initial = AircraftState(
        np.zeros(3),
        np.array([55.0, 0.0, 0.0]),
        np.zeros(3),
        np.array([1.0, 0.0, 0.0, 0.0]),
    )
    env = Environment(gravity_ned_m_s2=np.zeros(3))
    calls = []

    def guidance(state, time_s):
        return {
            "altitude_m": 1000.0 + time_s,
            "airspeed_m_s": 55.0,
            "course_rad": 0.0,
            "route_complete": False,
        }

    def controller(state, reference, environment, time_s, dt_s):
        calls.append(float(time_s))
        return ControlInput(elevator=-0.01, throttle=0.4 + time_s)

    history = Simulator(aircraft).run(
        initial,
        None,
        env,
        duration_s=0.3,
        dt_s=0.1,
        guard=SimulationGuardConfig(enabled=False),
        controller=controller,
        reference=guidance,
    )
    np.testing.assert_allclose(calls, [0.0, 0.1, 0.2, 0.3])
    assert aircraft.derivative_calls == 12
    assert history.reference.shape == (4, 4)
    assert history.reference_names == (
        "airspeed_m_s", "altitude_m", "course_rad", "route_complete"
    )
    np.testing.assert_allclose(history.reference[:, 1], [1000.0, 1000.1, 1000.2, 1000.3])
    np.testing.assert_allclose(history.control_command_rad[:, 1], -0.01)
    np.testing.assert_allclose(history.control_command_rad[:, 3], [0.4, 0.5, 0.6, 0.7])
    np.testing.assert_allclose(history.throttle_for_state, [0.4, 0.4, 0.5, 0.6])


def test_fixed_guidance_returns_stable_flight_reference():
    reference = FixedGuidance(altitude_m=1025.0, airspeed_m_s=54.0, course_rad=0.2)
    state = AircraftState(
        np.zeros(3), np.array([55.0, 0.0, 0.0]), np.zeros(3),
        np.array([1.0, 0.0, 0.0, 0.0]),
    )
    assert reference(state, 0.0) == {
        "altitude_m": 1025.0,
        "airspeed_m_s": 54.0,
        "course_rad": 0.2,
    }

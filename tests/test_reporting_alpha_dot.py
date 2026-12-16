from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from aircraft6dof import AircraftState, ControlInput, Environment
from aircraft6dof.aero import aerodynamic_loads
from aircraft6dof.airdata import air_data
from aircraft6dof.equations import alpha_dot_for_state
from aircraft6dof.mathutils import euler321_from_quat, quat_from_euler321
from aircraft6dof.reporting import _series
from main import build_aircraft


def test_reporting_reconstructs_alpha_dot_dependent_aero_loads_exactly():
    base = build_aircraft()
    parameters = replace(
        base.parameters,
        aero=replace(base.parameters.aero, CL_adot=1.35, Cm_adot=-4.8),
    )
    aircraft = type(base)(parameters)
    state = AircraftState(
        position_ned_m=np.array([15.0, -8.0, -1000.0]),
        velocity_body_m_s=np.array([49.0, 1.4, 5.1]),
        omega_body_rad_s=np.array([0.045, -0.035, 0.025]),
        quaternion_bn=quat_from_euler321(0.035, 0.06, -0.025),
    )
    environment = Environment(
        wind_ned_m_s=np.array([1.2, -0.7, 0.1]),
        gust_ned_m_s=np.array([0.4, -0.2, 0.15]),
        gust_dot_ned_m_s2=np.array([0.25, -0.35, 0.18]),
        gravity_ned_m_s2=np.array([0.0, 0.0, 9.80665]),
    )
    control = ControlInput(
        aileron=np.deg2rad(0.7),
        elevator=np.deg2rad(-1.3),
        rudder=np.deg2rad(0.4),
        throttle=0.62,
    )
    reported_state_throttle = 0.48
    command = np.array([[control.aileron, control.elevator, control.rudder, control.throttle]])
    surfaces = command[:, :3].copy()
    history = SimpleNamespace(
        time_s=np.array([0.0]),
        state=state.vector()[None, :],
        euler_rad=euler321_from_quat(state.quaternion_bn)[None, :],
        control_command_rad=command,
        actuator_deflection_rad=surfaces,
        actuator_deflection_for_state_rad=surfaces,
        reference=None,
        reference_names=(),
        throttle_for_state=np.array([0.48]),
    )

    rows = _series(history, None, lambda _time: environment, aircraft)
    state_control = ControlInput(
        aileron=control.aileron,
        elevator=control.elevator,
        rudder=control.rudder,
        throttle=reported_state_throttle,
    )
    air = air_data(state.velocity_body_m_s, state.quaternion_bn, environment)
    alpha_dot = alpha_dot_for_state(state, state_control, environment, parameters)
    expected_force, expected_moment, expected_coefficients = aerodynamic_loads(
        environment.density_kg_m3,
        air.velocity_body_m_s,
        air.alpha_rad,
        air.beta_rad,
        *state.omega_body_rad_s,
        parameters.geometry,
        surfaces[0],
        parameters.aero,
        alpha_dot,
    )

    assert alpha_dot != 0.0
    np.testing.assert_allclose(rows[0]["throttle"], reported_state_throttle)
    np.testing.assert_allclose(rows[0]["throttle_command"], control.throttle)
    np.testing.assert_allclose(rows[0]["alpha_dot_rad_s"], alpha_dot, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        [rows[0]["CL"], rows[0]["Cm"]],
        [expected_coefficients["CL"], expected_coefficients["Cm"]],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        [rows[0]["Fx_aero_N"], rows[0]["Fy_aero_N"], rows[0]["Fz_aero_N"]],
        expected_force,
        rtol=1e-12,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        [rows[0]["Mx_aero_Nm"], rows[0]["My_aero_Nm"], rows[0]["Mz_aero_Nm"]],
        expected_moment,
        rtol=1e-12,
        atol=1e-10,
    )

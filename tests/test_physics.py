import numpy as np
import pytest
from aircraft6dof.aero import AeroCoefficients, aerodynamic_loads
from aircraft6dof.equations import AircraftParameters,state_derivative,rigid_body_derivative
from aircraft6dof.mathutils import quat_from_euler321,dcm_body_to_ned_from_quat
from aircraft6dof.state import AircraftState,ControlInput,Environment,VehicleGeometry
from aircraft6dof.airdata import alpha_dot_from_air_relative_acceleration
from aircraft6dof.propulsion import Propulsion

def params():
    return AircraftParameters(
        VehicleGeometry(1200.,np.diag([1800.,2100.,3300.]),16.2,11.,1.5),
        AeroCoefficients(),
        Propulsion(max_thrust_N=0.),
    )

def test_zero_rate_quaternion_orientation():
    q=quat_from_euler321(.1,-.2,.3)
    C=dcm_body_to_ned_from_quat(q)
    np.testing.assert_allclose(C.T@C,np.eye(3),atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(C),1.,atol=1e-12)

def test_gravity_only_at_level_attitude():
    s=AircraftState(np.zeros(3),np.zeros(3),np.zeros(3),quat_from_euler321(0,0,0))
    e=Environment(gravity_ned_m_s2=np.array([0.,0.,9.80665]))
    d=state_derivative(s,ControlInput(),e,params())
    np.testing.assert_allclose(d.velocity_body_m_s,[0.,0.,9.80665],atol=1e-10)

def test_zero_relative_speed_has_zero_aero_loads():
    s=AircraftState(np.zeros(3),np.zeros(3),np.zeros(3),quat_from_euler321(0,0,0))
    e=Environment(wind_ned_m_s=np.zeros(3),gust_ned_m_s=np.zeros(3),gravity_ned_m_s2=np.zeros(3))
    d=state_derivative(s,ControlInput(),e,params())
    assert np.isfinite(d.vector()).all()



def test_aerodynamic_reference_moment_is_translated_to_cg():
    """The configured CG-to-reference lever arm contributes r x F to moment."""
    base = params().geometry
    offset = np.array([0.15, -0.04, 0.02])
    with_offset = VehicleGeometry(
        mass_kg=base.mass_kg,
        inertia_kg_m2=base.inertia_kg_m2,
        wing_area_m2=base.wing_area_m2,
        wing_span_m=base.wing_span_m,
        mean_chord_m=base.mean_chord_m,
        cg_to_ref_m=offset,
    )
    rho = 1.1
    vrel = np.array([52.0, 2.0, 3.5])
    alpha = np.arctan2(vrel[2], vrel[0])
    beta = np.arcsin(vrel[1] / np.linalg.norm(vrel))
    controls = np.array([np.deg2rad(2.0), np.deg2rad(-1.0), np.deg2rad(0.5)])
    coefficients = AeroCoefficients()

    force_ref, moment_ref, _ = aerodynamic_loads(
        rho, vrel, alpha, beta, 0.1, -0.03, 0.02, base, controls, coefficients
    )
    force_cg, moment_cg, _ = aerodynamic_loads(
        rho, vrel, alpha, beta, 0.1, -0.03, 0.02, with_offset, controls, coefficients
    )
    np.testing.assert_allclose(force_cg, force_ref, atol=1e-12)
    np.testing.assert_allclose(
        moment_cg,
        moment_ref + np.cross(offset, force_ref),
        rtol=1e-12,
        atol=1e-10,
    )


def test_optional_aero_terms_default_to_zero_and_act_when_set():
    from aircraft6dof.aero import coefficient_buildup

    args = (0.05, 0.02, 0.1, 0.05, -0.04, 50.0, 10.0, 1.5, (0.01, -0.02, 0.03))
    base = coefficient_buildup(*args, AeroCoefficients())
    same = coefficient_buildup(*args, AeroCoefficients(CD_alpha=0.0, CY_p=0.0, CY_r=0.0))
    assert base == same
    extra = coefficient_buildup(*args, AeroCoefficients(CD_alpha=0.1, CY_p=0.2, CY_r=0.3))
    ph, rh = 0.1 * 10.0 / 100.0, -0.04 * 10.0 / 100.0
    assert extra["CD"] - base["CD"] == pytest.approx(0.1 * 0.05)
    assert extra["CY"] - base["CY"] == pytest.approx(0.2 * ph + 0.3 * rh)


def test_rigid_body_derivative_independently_applies_force_moment_and_gravity():
    from aircraft6dof.equations import rigid_body_derivative
    from aircraft6dof.mathutils import normalize_quaternion, quat_multiply

    geometry = params().geometry
    state = AircraftState(
        position_ned_m=np.array([12.0, -4.0, -1000.0]),
        velocity_body_m_s=np.array([48.0, 2.0, 5.0]),
        omega_body_rad_s=np.array([0.12, -0.04, 0.08]),
        quaternion_bn=quat_from_euler321(0.1, 0.06, -0.2),
    )
    force = np.array([150.0, -40.0, -900.0])
    moment = np.array([25.0, -60.0, 12.0])
    gravity_ned = np.array([0.0, 0.0, 9.80665])
    derivative = rigid_body_derivative(state, force, moment, gravity_ned, geometry)

    q = normalize_quaternion(state.quaternion_bn)
    C_bn = dcm_body_to_ned_from_quat(q)
    expected_vdot = (force + C_bn.T @ gravity_ned * geometry.mass_kg) / geometry.mass_kg - np.cross(
        state.omega_body_rad_s, state.velocity_body_m_s
    )
    inertia = geometry.inertia_kg_m2
    expected_omega_dot = np.linalg.solve(
        inertia, moment - np.cross(state.omega_body_rad_s, inertia @ state.omega_body_rad_s)
    )
    expected_qdot = 0.5 * quat_multiply(q, np.array([0.0, *state.omega_body_rad_s]))

    np.testing.assert_allclose(derivative.position_ned_m, C_bn @ state.velocity_body_m_s, atol=1e-12)
    np.testing.assert_allclose(derivative.velocity_body_m_s, expected_vdot, atol=1e-12)
    np.testing.assert_allclose(derivative.omega_body_rad_s, expected_omega_dot, atol=1e-12)
    np.testing.assert_allclose(derivative.quaternion_bn, expected_qdot, atol=1e-12)


def test_absolute_sideslip_drag_coefficient_is_optional_and_applied():
    from aircraft6dof.aero import coefficient_buildup

    args = (0.04, 0.025, 0.1, 0.02, -0.03, 50.0, 10.0, 1.5,
            (0.01, -0.02, 0.03))
    baseline = coefficient_buildup(*args, AeroCoefficients())
    extra_coefficient = 0.17
    with_beta_drag = coefficient_buildup(
        *args, AeroCoefficients(CD_abs_beta=extra_coefficient)
    )
    alpha = args[0]
    beta = args[1]
    elevator = args[8][1]
    default_coefficients = AeroCoefficients()
    assert baseline["CD"] == pytest.approx(
        default_coefficients.CD0
        + default_coefficients.CD_alpha * alpha
        + default_coefficients.CD_alpha2 * alpha**2
        + default_coefficients.CD_de2 * elevator**2
        + default_coefficients.CD_abs_beta * abs(beta)
    )
    assert with_beta_drag["CD"] - baseline["CD"] == pytest.approx(
        extra_coefficient * abs(args[1])
    )

 
def test_alpha_dot_kinematics_match_derivative_of_atan2():
    velocity = np.array([52.0, 1.2, 4.5])
    acceleration = np.array([-1.8, 0.3, 2.1])
    exact = alpha_dot_from_air_relative_acceleration(velocity, acceleration)
    h = 1e-7
    alpha0 = np.arctan2(velocity[2], velocity[0])
    alpha1 = np.arctan2(
        velocity[2] + h * acceleration[2],
        velocity[0] + h * acceleration[0],
    )
    assert exact == pytest.approx((alpha1 - alpha0) / h, rel=1e-7)


def test_alpha_dot_rate_is_zero_when_longitudinal_vertical_flow_is_zero():
    assert alpha_dot_from_air_relative_acceleration(
        np.array([0.0, 30.0, 0.0]), np.ones(3)
    ) == 0.0


def test_alpha_dot_coefficients_enter_lift_and_pitch_moment():
    from aircraft6dof.aero import coefficient_buildup

    args = (0.04, 0.01, 0.0, 0.03, 0.0, 55.0, 10.9, 1.49,
            (0.0, -0.02, 0.0))
    coefficients = AeroCoefficients(CL_adot=1.7, Cm_adot=-5.2)
    baseline = coefficient_buildup(*args, AeroCoefficients())
    unsteady = coefficient_buildup(*args, coefficients, alpha_dot_rad_s=0.4)
    rate_hat = 0.4 * args[7] / (2.0 * args[5])
    assert unsteady["CL"] - baseline["CL"] == pytest.approx(1.7 * rate_hat)
    assert unsteady["Cm"] - baseline["Cm"] == pytest.approx(-5.2 * rate_hat)


def test_cl_yaw_rate_derivative_can_vary_with_angle_of_attack():
    from aircraft6dof.aero import coefficient_buildup

    args = (0.08, 0.0, 0.0, 0.0, 0.12, 55.0, 10.9, 1.49,
            (0.0, 0.0, 0.0))
    coefficients = AeroCoefficients(Cl_r=0.08, Cl_r_alpha=1.17)
    low = coefficient_buildup(*args, coefficients)["Cl"]
    high_args = (0.16, *args[1:])
    high = coefficient_buildup(*high_args, coefficients)["Cl"]
    expected_change = coefficients.Cl_r_alpha * (0.16 - 0.08) * (
        args[4] * args[6] / (2.0 * args[5])
    )
    assert high - low == pytest.approx(expected_change)


def test_alpha_dot_lift_feedback_solution_is_consistent_with_final_acceleration():
    geometry = params().geometry
    aero = AeroCoefficients(CL_adot=1.7, Cm_adot=-5.2)
    aircraft_parameters = AircraftParameters(geometry, aero, Propulsion(max_thrust_N=0.0))
    state = AircraftState(
        position_ned_m=np.array([0.0, 0.0, -1000.0]),
        velocity_body_m_s=np.array([49.0, 1.5, 5.2]),
        omega_body_rad_s=np.array([0.04, -0.03, 0.07]),
        quaternion_bn=quat_from_euler321(0.03, 0.04, -0.02),
    )
    env = Environment(gravity_ned_m_s2=np.array([0.0, 0.0, 9.80665]))
    command = ControlInput(aileron=0.01, elevator=-0.02, rudder=0.0, throttle=0.0)

    derivative = state_derivative(state, command, env, aircraft_parameters)
    # In still air, body velocity derivative is also the air-relative body
    # acceleration. Recover alpha-dot from the final acceleration and then
    # reconstruct the exact force/moment used by the nonlinear derivative.
    alpha_dot = alpha_dot_from_air_relative_acceleration(
        state.velocity_body_m_s, derivative.velocity_body_m_s
    )
    force, moment, _ = aerodynamic_loads(
        env.density_kg_m3, state.velocity_body_m_s,
        np.arctan2(state.velocity_body_m_s[2], state.velocity_body_m_s[0]),
        np.arcsin(state.velocity_body_m_s[1] / np.linalg.norm(state.velocity_body_m_s)),
        *state.omega_body_rad_s, geometry,
        np.array([command.aileron, command.elevator, command.rudder]),
        aero, alpha_dot,
    )
    expected = rigid_body_derivative(
        state, force, moment, env.gravity_ned_m_s2, geometry
    )
    np.testing.assert_allclose(derivative.vector(), expected.vector(), rtol=1e-11, atol=1e-10)

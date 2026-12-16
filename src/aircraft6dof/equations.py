from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .state import AircraftState,ControlInput,Environment,VehicleGeometry
from .aero import AeroCoefficients,aerodynamic_loads
from .airdata import air_data, alpha_dot_from_air_relative_acceleration
from .propulsion import Propulsion
from .mathutils import normalize_quaternion,quat_multiply,dcm_body_to_ned_from_quat

@dataclass(frozen=True)
class AircraftParameters:
    geometry:VehicleGeometry; aero:AeroCoefficients; propulsion:Propulsion

def rigid_body_derivative(s:AircraftState,force_body:np.ndarray,moment_body:np.ndarray,gravity_ned:np.ndarray,geometry:VehicleGeometry)->AircraftState:
    """Rigid-body equations of motion for a given applied (non-gravity) load.

    force_body / moment_body are the aerodynamic + propulsive force [N] and moment
    [N m] about the CG, in body axes. Gravity is added here from gravity_ned.
    Returns the state derivative: NED velocity, body acceleration (dv/dt with the
    omega x v term), body angular acceleration and the quaternion rate.
    """
    q=normalize_quaternion(s.quaternion_bn); vb=s.velocity_body_m_s; om=s.omega_body_rad_s; I=geometry.inertia_kg_m2; m=geometry.mass_kg
    C=dcm_body_to_ned_from_quat(q)
    total_f=force_body+C.T@gravity_ned*m
    vdot=total_f/m-np.cross(om,vb); odot=np.linalg.solve(I,moment_body-np.cross(om,I@om))
    qdot=.5*quat_multiply(q,np.array([0.,*om]))
    return AircraftState(C@vb,vdot,odot,qdot)

def alpha_dot_for_state(s: AircraftState, u: ControlInput, e: Environment, p: AircraftParameters) -> float:
    """Return the exact alpha-dot value used by the nonlinear aerodynamic model.

    Shared by dynamics and reporting so load reconstruction uses the same
    air-relative acceleration, propulsion, wind/gust derivative and algebraic
    CL_adot feedback as integration.
    """
    om = s.omega_body_rad_s
    air = air_data(s.velocity_body_m_s, s.quaternion_bn, e)
    controls = np.array([u.aileron, u.elevator, u.rudder], dtype=float)
    C = dcm_body_to_ned_from_quat(s.quaternion_bn)
    wind_dot_ned = (
        np.asarray(e.wind_dot_ned_m_s2, dtype=float)
        + np.asarray(e.gust_dot_ned_m_s2, dtype=float)
    )
    force_without_adot, _, _ = aerodynamic_loads(
        e.density_kg_m3, air.velocity_body_m_s, air.alpha_rad, air.beta_rad,
        *om, p.geometry, controls, p.aero, 0.0,
    )
    propulsion_force, _ = p.propulsion.force_and_moment(u.throttle, air.airspeed_m_s)
    air_accel_without_adot = (
        (force_without_adot + propulsion_force) / p.geometry.mass_kg
        + C.T @ e.gravity_ned_m_s2
        - np.cross(om, air.velocity_body_m_s)
        - C.T @ wind_dot_ned
    )
    alpha_dot = alpha_dot_from_air_relative_acceleration(
        air.velocity_body_m_s, air_accel_without_adot
    )

    u_air = float(air.velocity_body_m_s[0])
    w_air = float(air.velocity_body_m_s[2])
    flow_denominator = u_air * u_air + w_air * w_air
    if p.aero.CL_adot != 0.0 and flow_denominator > 1e-16:
        force_with_unit_adot, _, _ = aerodynamic_loads(
            e.density_kg_m3, air.velocity_body_m_s, air.alpha_rad, air.beta_rad,
            *om, p.geometry, controls, p.aero, 1.0,
        )
        acceleration_per_alpha_dot = (
            force_with_unit_adot - force_without_adot
        ) / p.geometry.mass_kg
        feedback = (
            u_air * acceleration_per_alpha_dot[2]
            - w_air * acceleration_per_alpha_dot[0]
        )
        numerator = alpha_dot * flow_denominator
        denominator = flow_denominator - feedback
        if abs(denominator) <= 1e-12 * max(flow_denominator, abs(feedback), 1.0):
            raise ValueError("alpha-dot/lift feedback is singular at this state")
        alpha_dot = float(numerator / denominator)
    return float(alpha_dot)


def state_derivative(s: AircraftState, u: ControlInput, e: Environment, p: AircraftParameters) -> AircraftState:
    """Assemble aerodynamic/propulsive loads and rigid-body dynamics."""
    air = air_data(s.velocity_body_m_s, s.quaternion_bn, e)
    controls = np.array([u.aileron, u.elevator, u.rudder], dtype=float)
    alpha_dot = alpha_dot_for_state(s, u, e, p)
    force_aero, moment_aero, _ = aerodynamic_loads(
        e.density_kg_m3, air.velocity_body_m_s, air.alpha_rad, air.beta_rad,
        *s.omega_body_rad_s, p.geometry, controls, p.aero, alpha_dot,
    )
    force_prop, moment_prop = p.propulsion.force_and_moment(u.throttle, air.airspeed_m_s)
    return rigid_body_derivative(
        s, force_aero + force_prop, moment_aero + moment_prop,
        e.gravity_ned_m_s2, p.geometry,
    )

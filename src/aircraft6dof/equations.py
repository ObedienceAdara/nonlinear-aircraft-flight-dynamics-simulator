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

def state_derivative(s:AircraftState,u:ControlInput,e:Environment,p:AircraftParameters)->AircraftState:
    """Assemble aerodynamic/propulsive loads and rigid-body dynamics.

    Alpha-dot is obtained by differentiating atan2(w_air, u_air). Since CL_adot
    changes lift, which changes the acceleration used to calculate alpha-dot,
    solve that scalar feedback algebraically. Cm_adot then contributes to the
    same-step pitching moment. This avoids a finite-difference or lagged-alpha
    approximation and is exact for the linear alpha-dot derivatives used here.
    """
    om=s.omega_body_rad_s
    a=air_data(s.velocity_body_m_s,s.quaternion_bn,e)
    controls=np.array([u.aileron,u.elevator,u.rudder])
    C=dcm_body_to_ned_from_quat(s.quaternion_bn)
    wind_dot_ned=(np.asarray(e.wind_dot_ned_m_s_s,dtype=float)
                  +np.asarray(e.gust_dot_ned_m_s_s,dtype=float))
    fb0,_,_=aerodynamic_loads(e.density_kg_m3,a.velocity_body_m_s,a.alpha_rad,a.beta_rad,
                              *om,p.geometry,controls,p.aero,0.0)
    fp,mp=p.propulsion.force_and_moment(u.throttle,a.airspeed_m_s)
    # d(V_air)/dt in body axes = F/m + C.T*g - omega x V_air - C.T*d(wind)/dt.
    air_accel_base=((fb0+fp)/p.geometry.mass_kg + C.T@e.gravity_ned_m_s2
                    -np.cross(om,a.velocity_body_m_s) - C.T@wind_dot_ned)
    alpha_dot=alpha_dot_from_air_relative_acceleration(a.velocity_body_m_s,air_accel_base)
    u_air,w_air=a.velocity_body_m_s[0],a.velocity_body_m_s[2]
    flow_denominator=u_air*u_air+w_air*w_air
    if p.aero.CL_adot != 0.0 and flow_denominator > 1e-16:
        # Evaluate the change in body-axis aerodynamic force per 1 rad/s of
        # alpha-dot so wind-axis rotation and CG moment conventions stay shared.
        fb1,_,_=aerodynamic_loads(e.density_kg_m3,a.velocity_body_m_s,a.alpha_rad,a.beta_rad,
                                  *om,p.geometry,controls,p.aero,1.0)
        accel_per_alpha_dot=(fb1-fb0)/p.geometry.mass_kg
        feedback=u_air*accel_per_alpha_dot[2]-w_air*accel_per_alpha_dot[0]
        numerator=alpha_dot*flow_denominator
        denominator=flow_denominator-feedback
        if abs(denominator) <= 1e-12*max(flow_denominator,abs(feedback),1.0):
            raise ValueError("alpha-dot/lift feedback is singular at this state")
        alpha_dot=float(numerator/denominator)
    fb,mb,_=aerodynamic_loads(e.density_kg_m3,a.velocity_body_m_s,a.alpha_rad,a.beta_rad,
                              *om,p.geometry,controls,p.aero,alpha_dot)
    return rigid_body_derivative(s,fb+fp,mb+mp,e.gravity_ned_m_s2,p.geometry)
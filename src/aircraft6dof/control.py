"""Sampled-data longitudinal and lateral-directional flight controllers.

Controller outputs are absolute surface/throttle commands. Integrators are updated
once per controller sample, not once per RK4 derivative evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .airdata import air_data
from .mathutils import dcm_body_to_ned_from_quat, euler321_from_quat
from .state import ControlInput


def wrap_angle_rad(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return float((float(angle) + np.pi) % (2.0 * np.pi) - np.pi)


def _clip(value: float, lower: float, upper: float) -> float:
    return float(np.clip(float(value), float(lower), float(upper)))


def _finite_reference(reference, key: str) -> float:
    try:
        value = float(reference[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"reference must contain numeric {key!r}") from exc
    if not np.isfinite(value):
        raise ValueError(f"reference {key!r} must be finite")
    return value


@dataclass(frozen=True)
class LongitudinalGains:
    """Cascade gains; these are generic demonstration values, not tuned aircraft data."""

    altitude_kp_rad_per_m: float = 0.0018
    altitude_ki_rad_per_m_s: float = 0.000015
    climb_rate_kd_rad_per_m_s: float = 0.012
    pitch_kp_elevator_per_rad: float = 0.85
    pitch_rate_kd_elevator_per_rad_s: float = 0.35
    speed_kp_throttle_per_m_s: float = 0.025
    speed_ki_throttle_per_m: float = 0.0015
    max_pitch_offset_rad: float = float(np.deg2rad(12.0))
    max_elevator_rad: float = float(np.deg2rad(25.0))
    min_throttle: float = 0.0
    max_throttle: float = 1.0
    altitude_integral_limit_m_s: float = 2000.0
    speed_integral_limit_m_s: float = 100.0


@dataclass(frozen=True)
class LateralGains:
    """Course-to-bank, bank-to-aileron and yaw/sideslip damping gains."""

    course_kp: float = 1.1
    roll_kp_aileron_per_rad: float = 0.75
    roll_rate_kd_aileron_per_rad_s: float = 0.28
    sideslip_k_beta: float = 0.45
    yaw_rate_k_r: float = 0.12
    max_bank_rad: float = float(np.deg2rad(25.0))
    max_aileron_rad: float = float(np.deg2rad(25.0))
    max_rudder_rad: float = float(np.deg2rad(25.0))


class LongitudinalController:
    """Altitude/pitch and airspeed/throttle cascades."""

    def __init__(
        self,
        trim_controls: ControlInput,
        trim_pitch_rad: float,
        gains: LongitudinalGains | None = None,
    ):
        self.trim_controls = trim_controls
        self.trim_pitch_rad = float(trim_pitch_rad)
        self.gains = LongitudinalGains() if gains is None else gains
        self.altitude_integral = 0.0
        self.speed_integral = 0.0
        self.last_pitch_command_rad = self.trim_pitch_rad

    def reset(self) -> None:
        self.altitude_integral = 0.0
        self.speed_integral = 0.0
        self.last_pitch_command_rad = self.trim_pitch_rad

    def command(self, state, reference, environment, dt_s: float) -> tuple[float, float]:
        if not np.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("controller dt_s must be positive and finite")
        g = self.gains
        altitude_ref = _finite_reference(reference, "altitude_m")
        speed_ref = _finite_reference(reference, "airspeed_m_s")
        if speed_ref <= 0.0:
            raise ValueError("reference airspeed_m_s must be positive")

        euler = euler321_from_quat(state.quaternion_bn)
        pitch_rad = float(euler[1])
        altitude_m = -float(state.position_ned_m[2])
        altitude_error = altitude_ref - altitude_m
        self.altitude_integral = _clip(
            self.altitude_integral + altitude_error * dt_s,
            -g.altitude_integral_limit_m_s,
            g.altitude_integral_limit_m_s,
        )

        ground_velocity_ned = dcm_body_to_ned_from_quat(state.quaternion_bn) @ state.velocity_body_m_s
        climb_rate_m_s = -float(ground_velocity_ned[2])
        pitch_offset = (
            g.altitude_kp_rad_per_m * altitude_error
            + g.altitude_ki_rad_per_m_s * self.altitude_integral
            - g.climb_rate_kd_rad_per_m_s * climb_rate_m_s
        )
        pitch_command = _clip(
            self.trim_pitch_rad + pitch_offset,
            self.trim_pitch_rad - g.max_pitch_offset_rad,
            self.trim_pitch_rad + g.max_pitch_offset_rad,
        )
        self.last_pitch_command_rad = pitch_command
        pitch_error = pitch_command - pitch_rad
        elevator = (
            self.trim_controls.elevator
            - g.pitch_kp_elevator_per_rad * pitch_error
            - g.pitch_rate_kd_elevator_per_rad_s * float(state.omega_body_rad_s[1])
        )
        elevator = _clip(elevator, -g.max_elevator_rad, g.max_elevator_rad)

        measured_speed = air_data(
            state.velocity_body_m_s, state.quaternion_bn, environment
        ).airspeed_m_s
        speed_error = speed_ref - measured_speed
        self.speed_integral = _clip(
            self.speed_integral + speed_error * dt_s,
            -g.speed_integral_limit_m_s,
            g.speed_integral_limit_m_s,
        )
        throttle = (
            self.trim_controls.throttle
            + g.speed_kp_throttle_per_m_s * speed_error
            + g.speed_ki_throttle_per_m * self.speed_integral
        )
        throttle = _clip(throttle, g.min_throttle, g.max_throttle)
        return elevator, throttle


class LateralDirectionalController:
    """Ground-course/roll cascade with sideslip and yaw-rate damping."""

    def __init__(
        self,
        trim_controls: ControlInput,
        trim_roll_rad: float,
        gains: LateralGains | None = None,
    ):
        self.trim_controls = trim_controls
        self.trim_roll_rad = float(trim_roll_rad)
        self.gains = LateralGains() if gains is None else gains
        self.last_roll_command_rad = self.trim_roll_rad

    def reset(self) -> None:
        self.last_roll_command_rad = self.trim_roll_rad

    def command(self, state, reference, environment, dt_s: float) -> tuple[float, float]:
        if not np.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("controller dt_s must be positive and finite")
        course_ref = _finite_reference(reference, "course_rad")
        g = self.gains
        C_bn = dcm_body_to_ned_from_quat(state.quaternion_bn)
        ground_velocity_ned = C_bn @ state.velocity_body_m_s
        horizontal_speed = float(np.hypot(ground_velocity_ned[0], ground_velocity_ned[1]))
        if horizontal_speed > 1e-6:
            measured_course = float(np.arctan2(ground_velocity_ned[1], ground_velocity_ned[0]))
        else:
            measured_course = float(euler321_from_quat(state.quaternion_bn)[2])
        course_error = wrap_angle_rad(course_ref - measured_course)
        roll_command = _clip(
            self.trim_roll_rad + g.course_kp * course_error,
            -g.max_bank_rad,
            g.max_bank_rad,
        )
        self.last_roll_command_rad = roll_command
        roll_rad = float(euler321_from_quat(state.quaternion_bn)[0])
        roll_error = roll_command - roll_rad
        aileron = (
            self.trim_controls.aileron
            + g.roll_kp_aileron_per_rad * roll_error
            - g.roll_rate_kd_aileron_per_rad_s * float(state.omega_body_rad_s[0])
        )
        aileron = _clip(aileron, -g.max_aileron_rad, g.max_aileron_rad)

        beta = air_data(
            state.velocity_body_m_s, state.quaternion_bn, environment
        ).beta_rad
        yaw_rate = float(state.omega_body_rad_s[2])
        rudder = (
            self.trim_controls.rudder
            - g.sideslip_k_beta * beta
            - g.yaw_rate_k_r * yaw_rate
        )
        rudder = _clip(rudder, -g.max_rudder_rad, g.max_rudder_rad)
        return aileron, rudder


class CascadedFlightController:
    """Combine longitudinal and lateral-directional sampled-data controllers.

    The callback signature matches Simulator.run(controller=...):
    (state, reference, environment, time_s, dt_s) -> ControlInput.
    """

    def __init__(
        self,
        trim_controls: ControlInput,
        trim_euler_rad,
        longitudinal_gains: LongitudinalGains | None = None,
        lateral_gains: LateralGains | None = None,
    ):
        trim_euler = np.asarray(trim_euler_rad, dtype=float)
        if trim_euler.shape != (3,) or not np.isfinite(trim_euler).all():
            raise ValueError("trim_euler_rad must be a finite [roll, pitch, yaw] vector")
        self.longitudinal = LongitudinalController(
            trim_controls, float(trim_euler[1]), longitudinal_gains
        )
        self.lateral = LateralDirectionalController(
            trim_controls, float(trim_euler[0]), lateral_gains
        )

    def reset(self) -> None:
        self.longitudinal.reset()
        self.lateral.reset()

    def __call__(self, state, reference, environment, time_s: float, dt_s: float) -> ControlInput:
        del time_s
        elevator, throttle = self.longitudinal.command(state, reference, environment, dt_s)
        aileron, rudder = self.lateral.command(state, reference, environment, dt_s)
        return ControlInput(
            aileron=aileron,
            elevator=elevator,
            rudder=rudder,
            throttle=throttle,
        )

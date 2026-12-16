"""Time integration, actuator dynamics, and fail-fast health checks."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .actuators import ActuatorSet
from .airdata import air_data
from .integrators import RK4StateError, rk4_step
from .mathutils import euler321_from_quat
from .state import AircraftState, ControlInput


@dataclass(frozen=True)
class SimulationGuardConfig:
    """Configurable fail-fast simulation sanity checks.

    Defaults are deliberately broad generic numerical-sanity limits rather
    than aircraft certification limits. Set ``enabled=False`` or individual
    bounds to ``None`` for intentionally extreme test cases.
    """

    enabled: bool = True
    max_airspeed_m_s: float | None = 400.0
    max_angular_rate_rad_s: float | None = 12.0
    max_abs_alpha_rad: float | None = float(np.deg2rad(179.5))
    max_abs_beta_rad: float | None = float(np.deg2rad(89.5))
    history_size: int = 10

    def __post_init__(self):
        if self.history_size < 1:
            raise ValueError("history_size must be >= 1")
        bounds = {
            "max_airspeed_m_s": self.max_airspeed_m_s,
            "max_angular_rate_rad_s": self.max_angular_rate_rad_s,
            "max_abs_alpha_rad": self.max_abs_alpha_rad,
            "max_abs_beta_rad": self.max_abs_beta_rad,
        }
        for name, value in bounds.items():
            if value is not None and (not np.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be positive and finite, or None")


class SimulationDivergenceError(RuntimeError):
    """Fail-fast simulation diagnostic containing the last valid states."""

    def __init__(self, *, time_s: float, step_index: int, field: str, reason: str, last_valid_states):
        self.time_s = float(time_s)
        self.step_index = int(step_index)
        self.field = field
        self.reason = reason
        self.last_valid_states = list(last_valid_states)
        super().__init__(self.report())

    def report(self) -> str:
        lines = [
            "Simulation stopped by divergence/sanity guard.",
            f"Failed at t={self.time_s:.6f} s, step={self.step_index}.",
            f"Offending field: {self.field}.",
            f"Reason: {self.reason}",
            f"Last {len(self.last_valid_states)} valid state(s):",
        ]
        for t, vector in self.last_valid_states:
            lines.append(f"  t={t:.6f} s: {np.asarray(vector).tolist()}")
        return "\n".join(lines)


@dataclass
class SimulationHistory:
    time_s: np.ndarray
    state: np.ndarray
    euler_rad: np.ndarray
    control_command_rad: np.ndarray
    actuator_deflection_rad: np.ndarray
    actuator_deflection_for_state_rad: np.ndarray
    reference: np.ndarray | None = None
    reference_names: tuple[str, ...] = ()
    throttle_for_state: np.ndarray | None = None


class Simulator:
    def __init__(self, aircraft):
        self.aircraft = aircraft

    @staticmethod
    def _state_fields(state: AircraftState):
        return (
            ("position_ned_m", state.position_ned_m),
            ("velocity_body_m_s", state.velocity_body_m_s),
            ("omega_body_rad_s", state.omega_body_rad_s),
            ("quaternion_bn", state.quaternion_bn),
        )

    @classmethod
    def _check_state_finite(cls, state: AircraftState, time_s: float, step_index: int):
        for name, value in cls._state_fields(state):
            if not np.all(np.isfinite(value)):
                bad = np.flatnonzero(~np.isfinite(value)).tolist()
                raise SimulationDivergenceError(
                    time_s=time_s,
                    step_index=step_index,
                    field=name,
                    reason=f"state contains non-finite value(s) at indices {bad}: {np.asarray(value).tolist()}",
                    last_valid_states=[],
                )


    @classmethod
    def _check_sanity(cls, state: AircraftState, environment, guard: SimulationGuardConfig, time_s: float, step_index: int):
        if not guard.enabled:
            return
        air = air_data(state.velocity_body_m_s, state.quaternion_bn, environment)
        V, alpha, beta = air.airspeed_m_s, air.alpha_rad, air.beta_rad
        angular_rate = float(np.linalg.norm(state.omega_body_rad_s))
        checks = (
            ("airspeed_magnitude", V, guard.max_airspeed_m_s, "airspeed magnitude"),
            ("angular_rate_magnitude", angular_rate, guard.max_angular_rate_rad_s, "angular-rate magnitude"),
            ("angle_of_attack", abs(alpha), guard.max_abs_alpha_rad, "|angle of attack|"),
            ("sideslip_angle", abs(beta), guard.max_abs_beta_rad, "|sideslip|"),
        )
        for field, value, limit, label in checks:
            if not np.isfinite(value):
                raise SimulationDivergenceError(
                    time_s=time_s,
                    step_index=step_index,
                    field=field,
                    reason=f"{label} became non-finite: value={value!r}",
                    last_valid_states=[],
                )
            if limit is not None and value > limit:
                raise SimulationDivergenceError(
                    time_s=time_s,
                    step_index=step_index,
                    field=field,
                    reason=f"{label}={value:.9g} exceeds configured limit={limit:.9g}",
                    last_valid_states=[],
                )

    @staticmethod
    def _reference_mapping(reference_value):
        if reference_value is None:
            raise ValueError("reference callback returned None")
        if hasattr(reference_value, "as_dict"):
            reference_value = reference_value.as_dict()
        if not isinstance(reference_value, Mapping):
            raise TypeError("reference must be a mapping of scalar telemetry values")
        values = {}
        for key, value in reference_value.items():
            if isinstance(value, (bool, np.bool_)):
                numeric = float(value)
            elif isinstance(value, (int, float, np.number)):
                numeric = float(value)
            else:
                raise TypeError(f"reference value {key!r} must be numeric or boolean")
            if not np.isfinite(numeric):
                raise ValueError(f"reference value {key!r} must be finite")
            values[str(key)] = numeric
        return values

    def run(
        self,
        initial,
        controls,
        environment,
        duration_s,
        dt_s,
        actuators: ActuatorSet | None = None,
        guard: SimulationGuardConfig | None = None,
        *,
        controller=None,
        reference=None,
    ):
        """Run legacy open-loop inputs or a sampled-data state-feedback controller.

        With a controller, reference must be a mapping or a callback accepting
        (state, time_s). The controller callback accepts
        (state, reference, environment, time_s, dt_s) and returns ControlInput.
        It is evaluated once at each integration boundary and its command is
        held across all four RK4 substages. This prevents controller integrators
        and stateful guidance from advancing four times per physical timestep.

        Without a controller, existing time-only controls and environment
        callbacks retain their original RK4-stage sampling semantics.
        """
        if not np.isfinite(duration_s) or duration_s <= 0.0:
            raise ValueError("duration_s must be positive and finite")
        if not np.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("dt_s must be positive and finite")
        if controller is not None and reference is None:
            raise ValueError("reference is required when a feedback controller is supplied")
        if controller is None and controls is None:
            raise ValueError("controls or controller must be supplied")

        guard = SimulationGuardConfig() if guard is None else guard
        n = int(round(duration_s / dt_s))
        t = np.linspace(0.0, n * dt_s, n + 1)
        X = np.empty((n + 1, 13))
        E = np.empty((n + 1, 3))
        C = np.empty((n + 1, 4))
        A = np.empty((n + 1, 3))
        A_state = np.empty((n + 1, 3))
        T_state = np.empty(n + 1, dtype=float)
        s = initial
        recent_valid = deque(maxlen=guard.history_size)

        def at(value, time):
            return value(time) if callable(value) else value

        def reference_at(state, time):
            if reference is None:
                return None
            value = reference(state, float(time)) if callable(reference) else reference
            return self._reference_mapping(value)

        def command_at(state, reference_value, environment_value, time):
            value = controller(
                state, reference_value, environment_value, float(time), float(dt_s)
            )
            if not isinstance(value, ControlInput):
                raise TypeError("controller must return an aircraft6dof.ControlInput")
            return value

        initial_time = float(t[0])
        self._check_state_finite(s, initial_time, 0)
        env0 = at(environment, initial_time)
        self._check_sanity(s, env0, guard, initial_time, 0)
        recent_valid.append((initial_time, s.vector().copy()))

        reference_current = reference_at(s, initial_time)
        reference_names = tuple(sorted(reference_current)) if reference_current is not None else ()
        reference_history = (
            np.empty((n + 1, len(reference_names)), dtype=float)
            if reference_current is not None else None
        )

        def store_reference(index, values):
            if reference_history is None:
                return
            if values is None or tuple(sorted(values)) != reference_names:
                raise ValueError("reference keys must remain constant throughout a simulation")
            reference_history[index] = [values[name] for name in reference_names]

        store_reference(0, reference_current)
        current_command = (
            command_at(s, reference_current, env0, initial_time)
            if controller is not None else at(controls, initial_time)
        )
        X[0] = s.vector()
        E[0] = euler321_from_quat(s.quaternion_bn)
        C[0] = np.array([
            current_command.aileron,
            current_command.elevator,
            current_command.rudder,
            current_command.throttle,
        ], dtype=float)
        T_state[0] = float(current_command.throttle)
        if actuators is None:
            initial_actual = C[0, :3].copy()
        else:
            initial_actual = np.array([
                actuators.aileron.position_rad,
                actuators.elevator.position_rad,
                actuators.rudder.position_rad,
            ])
        A[0] = initial_actual
        A_state[0] = initial_actual

        for i in range(n):
            ti = float(t[i])
            command = current_command if controller is not None else at(controls, ti)
            command_vec = np.array([
                command.aileron, command.elevator, command.rudder, command.throttle
            ], dtype=float)
            actual_surfaces = (
                command_vec[:3].copy() if actuators is None
                else actuators.step(command_vec[:3], dt_s)
            )
            C[i] = command_vec
            A[i] = actual_surfaces
            stage_surfaces = actual_surfaces.copy()
            stage_throttle = float(command.throttle)

            def derivative_at_stage(x, stage_time_s):
                nonlocal stage_surfaces, stage_throttle
                if controller is not None:
                    stage_command = command
                    stage_input_time = float(stage_time_s)
                else:
                    stage_input_time = float(stage_time_s)
                    # A grid-aligned step is right-continuous at the next
                    # interval's start, not at this interval's k4 endpoint.
                    if stage_input_time > ti + 0.5 * dt_s:
                        stage_input_time = float(np.nextafter(stage_input_time, ti))
                    stage_command = at(controls, stage_input_time)

                if actuators is None:
                    stage_surfaces = np.array([
                        stage_command.aileron,
                        stage_command.elevator,
                        stage_command.rudder,
                    ], dtype=float)
                else:
                    stage_surfaces = actual_surfaces
                stage_environment = at(environment, stage_input_time)
                stage_throttle = float(stage_command.throttle)
                effective = ControlInput(
                    aileron=float(stage_surfaces[0]),
                    elevator=float(stage_surfaces[1]),
                    rudder=float(stage_surfaces[2]),
                    throttle=stage_throttle,
                )
                return self.aircraft.derivative(x, effective, stage_environment)

            try:
                s = rk4_step(
                    s, dt_s, derivative_at_stage,
                    time_s=float(t[i + 1]), step_index=i + 1,
                    stage_time_s=ti,
                )
                env_end = at(environment, float(t[i + 1]))
                self._check_sanity(s, env_end, guard, float(t[i + 1]), i + 1)
            except RK4StateError as exc:
                raise SimulationDivergenceError(
                    time_s=float(t[i + 1]),
                    step_index=i + 1,
                    field="rk4_output_state",
                    reason=str(exc),
                    last_valid_states=list(recent_valid),
                ) from None
            except SimulationDivergenceError as exc:
                exc.last_valid_states = list(recent_valid)
                exc.args = (exc.report(),)
                raise

            A_state[i + 1] = stage_surfaces
            T_state[i + 1] = stage_throttle
            X[i + 1] = s.vector()
            E[i + 1] = euler321_from_quat(s.quaternion_bn)
            recent_valid.append((float(t[i + 1]), s.vector().copy()))

            reference_current = reference_at(s, float(t[i + 1]))
            store_reference(i + 1, reference_current)
            if controller is not None:
                current_command = command_at(
                    s, reference_current, env_end, float(t[i + 1])
                )

        final_command = (
            current_command if controller is not None else at(controls, float(t[-1]))
        )
        C[-1] = np.array([
            final_command.aileron,
            final_command.elevator,
            final_command.rudder,
            final_command.throttle,
        ], dtype=float)
        if actuators is None:
            A[-1] = C[-1, :3]
        else:
            A[-1] = np.array([
                actuators.aileron.position_rad,
                actuators.elevator.position_rad,
                actuators.rudder.position_rad,
            ])

        return SimulationHistory(
            t, X, E, C, A, A_state,
            reference=reference_history,
            reference_names=reference_names,
            throttle_for_state=T_state,
        )

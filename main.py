"""Project-level entry point for the nonlinear aircraft 6-DOF simulator."""

from pathlib import Path
import argparse
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aircraft6dof import (
    AircraftModel,
    AircraftState,
    ControlInput,
    Environment,
    SimulationDivergenceError,
    Simulator,
    TrimCondition,
    VehicleGeometry,
)
from aircraft6dof.actuators import ActuatorChannel, ActuatorSet
from aircraft6dof.control import CascadedFlightController
from aircraft6dof.guidance import FixedGuidance, Waypoint, WaypointGuidance
from aircraft6dof.aero import AeroCoefficients
from aircraft6dof.atmosphere import standard_atmosphere
from aircraft6dof.equations import AircraftParameters
from aircraft6dof.propulsion import Propulsion
from aircraft6dof.reporting import export_simulation
from aircraft6dof.wind import OneMinusCosineGust
from aircraft6dof.trim import trim

OUTPUT_DIR = ROOT / "outputs"
REFERENCE_ALTITUDE_M = 1000.0

SCENARIO_CONFIGS = {
    "trim-hold": {
        "description": "Trimmed straight-and-level hold in still air; no control disturbance.",
        "duration_s": 20.0, "dt_s": 0.02,
    },
    "longitudinal-doublet": {
        "description": "Small +/-1 deg elevator doublet in still air; isolates longitudinal response.",
        "duration_s": 40.0, "dt_s": 0.02,
    },
    "lateral-pulse": {
        "description": "Small +1 deg aileron pulse in still air with rudder held at trim.",
        "duration_s": 20.0, "dt_s": 0.02,
    },
    "gust-response": {
        "description": "Trim controls held while steady wind and a one-minus-cosine gust act on the aircraft.",
        "duration_s": 40.0, "dt_s": 0.02,
    },
    "combined-demo": {
        "description": "Original open-loop combined demo: elevator, throttle, lateral commands, wind and gust.",
        "duration_s": 40.0, "dt_s": 0.02,
    },
    "closed-loop-altitude-hold": {
        "description": "Closed-loop altitude and airspeed hold using cascaded pitch/elevator and speed/throttle feedback.",
        "duration_s": 55.0, "dt_s": 0.02,
    },
    "closed-loop-waypoint": {
        "description": "Closed-loop waypoint route using pure-pursuit course guidance and longitudinal/lateral-directional feedback.",
        "duration_s": 100.0, "dt_s": 0.02,
    },
}


def build_aircraft() -> AircraftModel:
    geometry = VehicleGeometry(
        mass_kg=1200.0,
        inertia_kg_m2=np.diag([1800.0, 2500.0, 4200.0]),
        wing_area_m2=16.2,
        wing_span_m=10.9,
        mean_chord_m=1.49,
        # Explicit generic-demo assumption: aerodynamic coefficient moments are
        # interpreted about a reference point 0.15 m forward of the CG. This is
        # illustrative, not aircraft-specific data. The trim is sensitive to it;
        # use the measured/reference-frame-consistent offset when real data exist.
        cg_to_ref_m=np.array([0.15, 0.0, 0.0]),
    )
    aero = AeroCoefficients(
        CL0=0.25,
        CL_alpha=5.2,
        CL_de=0.55,
        CL_q=7.0,
        CD0=0.032,
        CD_alpha2=0.32,
        CD_de2=0.02,
        CY_beta=-0.75,
        CY_da=0.02,
        CY_dr=0.18,
        Cl_beta=-0.12,
        Cl_p=-0.50,
        Cl_r=0.18,
        Cl_da=0.16,
        Cl_dr=0.03,
        Cm0=0.03,
        Cm_alpha=-1.05,
        Cm_q=-10.0,
        Cm_de=-1.15,
        Cn_beta=0.18,
        Cn_p=-0.06,
        Cn_r=-0.20,
        # Positive Cn_da is proverse yaw in this sign convention; the dedicated adverse-yaw
        # study intentionally overrides this parameter so the opposite-sign phenomenon can be isolated.
        Cn_da=0.02,
        Cn_dr=-0.10,
    )
    propulsion = Propulsion(
        max_thrust_N=4200.0,
        thrust_velocity_factor=0.25,
        thrust_arm_m=np.array([-1.2, 0.0, 0.0]),
    )
    return AircraftModel(AircraftParameters(geometry=geometry, aero=aero, propulsion=propulsion))


def build_actuators(initial_controls: ControlInput | None = None) -> ActuatorSet:
    """Build provisional actuator channels initialized at the baseline trim.

    Time constants and limits are demonstration assumptions, not identified
    hardware data. Supply initial_controls so surfaces begin at trim deflections
    instead of introducing a startup actuator transient.
    """
    baseline = ControlInput() if initial_controls is None else initial_controls
    return ActuatorSet(
        aileron=ActuatorChannel(
            time_constant_s=0.15,
            rate_limit_rad_s=np.deg2rad(80.0),
            position_limit_rad=np.deg2rad(25.0),
            position_rad=baseline.aileron,
        ),
        elevator=ActuatorChannel(
            time_constant_s=0.20,
            rate_limit_rad_s=np.deg2rad(50.0),
            position_limit_rad=np.deg2rad(25.0),
            position_rad=baseline.elevator,
        ),
        rudder=ActuatorChannel(
            time_constant_s=0.20,
            rate_limit_rad_s=np.deg2rad(40.0),
            position_limit_rad=np.deg2rad(30.0),
            position_rad=baseline.rudder,
        ),
    )


def trim_initial_condition(aircraft: AircraftModel, env: Environment):
    """Solve the default straight, level 55 m/s trim at the reference altitude."""
    return trim(
        aircraft,
        env,
        TrimCondition(airspeed_m_s=55.0, altitude_m=REFERENCE_ALTITUDE_M),
    )


def initial_state(
    aircraft: AircraftModel | None = None,
    env: Environment | None = None,
) -> AircraftState:
    """Return a trim-consistent initial state for the default demo condition."""
    model = build_aircraft() if aircraft is None else aircraft
    initial_environment = environment(0.0) if env is None else env
    return trim_initial_condition(model, initial_environment).state


def controls(t: float, baseline: ControlInput | None = None) -> ControlInput:
    """Scheduled control increments about a baseline (trim for the main run).

    With no baseline, retain the original demonstration schedule for callers
    that use this function independently.
    """
    base = ControlInput(throttle=0.72) if baseline is None else baseline
    return ControlInput(
        aileron=base.aileron + np.deg2rad(3.0 if 18.0 <= t < 26.0 else 0.0),
        elevator=base.elevator + np.deg2rad(-1.5 if 8.0 <= t < 16.0 else 0.0),
        rudder=base.rudder + np.deg2rad(1.0 if 18.0 <= t < 26.0 else 0.0),
        throttle=min(1.0, base.throttle + (0.10 if t >= 12.0 else 0.0)),
    )


def environment(t: float) -> Environment:
    """Combined-demo atmosphere, steady wind and analytic one-minus-cosine gust."""
    atm = standard_atmosphere(REFERENCE_ALTITUDE_M)
    gust = OneMinusCosineGust(
        amplitude_m_s=np.array([0.0, 4.0, 2.0]),
        start_s=10.0,
        duration_s=12.0,
    )
    return Environment(
        wind_ned_m_s=np.array([5.0, 2.0, 0.0]),
        gust_ned_m_s=gust.value(t),
        gust_dot_ned_m_s2=gust.derivative(t),
        density_kg_m3=atm.density_kg_m3,
        speed_of_sound_m_s=atm.speed_of_sound_m_s,
        gravity_ned_m_s2=np.array([0.0, 0.0, 9.806]),
    )


def still_air_environment(t: float) -> Environment:
    """Fixed 1,000 m atmosphere with zero wind and gust."""
    del t
    atm = standard_atmosphere(REFERENCE_ALTITUDE_M)
    return Environment(
        density_kg_m3=atm.density_kg_m3,
        speed_of_sound_m_s=atm.speed_of_sound_m_s,
        gravity_ned_m_s2=np.array([0.0, 0.0, 9.806]),
    )


def scenario_environment(name: str, t: float) -> Environment:
    """Return the environment profile for a named open-loop demo scenario."""
    if name not in SCENARIO_CONFIGS:
        raise ValueError(f"unknown scenario {name!r}; choose from {tuple(SCENARIO_CONFIGS)}")
    return environment(t) if name in ("gust-response", "combined-demo") else still_air_environment(t)


def scenario_controls(name: str, t: float, baseline: ControlInput) -> ControlInput:
    """Return the scenario command schedule as increments about a solved trim."""
    if name not in SCENARIO_CONFIGS:
        raise ValueError(f"unknown scenario {name!r}; choose from {tuple(SCENARIO_CONFIGS)}")
    if name == "combined-demo":
        return controls(t, baseline)
    if name in ("trim-hold", "gust-response"):
        return baseline
    if name == "longitudinal-doublet":
        delta = (1.0 if 1.0 <= t < 2.0 else -1.0 if 2.0 <= t < 3.0 else 0.0)
        return ControlInput(
            aileron=baseline.aileron,
            elevator=baseline.elevator + np.deg2rad(delta),
            rudder=baseline.rudder,
            throttle=baseline.throttle,
        )
    if name == "lateral-pulse":
        delta = 1.0 if 1.0 <= t < 2.5 else 0.0
        return ControlInput(
            aileron=baseline.aileron + np.deg2rad(delta),
            elevator=baseline.elevator,
            rudder=baseline.rudder,
            throttle=baseline.throttle,
        )
    raise ValueError(f"scenario {name!r} has no command schedule")


def run_scenario(name: str, output_dir: Path | None = None) -> int:
    config = SCENARIO_CONFIGS[name]
    aircraft = build_aircraft()
    environment_of_t = lambda t: scenario_environment(name, t)
    env0 = environment_of_t(0.0)
    initial_condition = trim_initial_condition(aircraft, env0)
    actuators = build_actuators(initial_condition.controls)

    controller = None
    guidance = None
    if name == "closed-loop-altitude-hold":
        guidance = FixedGuidance(
            altitude_m=REFERENCE_ALTITUDE_M + 20.0,
            airspeed_m_s=initial_condition.condition.airspeed_m_s,
            course_rad=0.0,
        )
        controller = CascadedFlightController(
            initial_condition.controls, initial_condition.euler_rad
        )
    elif name == "closed-loop-waypoint":
        guidance = WaypointGuidance(
            [
                Waypoint(0.0, 0.0, REFERENCE_ALTITUDE_M, 55.0),
                Waypoint(1300.0, 0.0, REFERENCE_ALTITUDE_M + 15.0, 55.0),
                Waypoint(2500.0, 300.0, REFERENCE_ALTITUDE_M + 25.0, 55.0),
                Waypoint(3600.0, 900.0, REFERENCE_ALTITUDE_M + 20.0, 55.0),
            ],
            acceptance_radius_m=45.0,
            lookahead_distance_m=240.0,
        )
        controller = CascadedFlightController(
            initial_condition.controls, initial_condition.euler_rad
        )

    control_schedule = (
        None if controller is not None
        else lambda t: scenario_controls(name, t, initial_condition.controls)
    )
    out_dir = (Path(output_dir) if output_dir is not None else
               OUTPUT_DIR if name == "combined-demo" else OUTPUT_DIR / name)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        history = Simulator(aircraft).run(
            initial_condition.state,
            control_schedule,
            environment_of_t,
            duration_s=config["duration_s"],
            dt_s=config["dt_s"],
            actuators=actuators,
            controller=controller,
            reference=guidance,
        )
        export_simulation(
            history,
            out_dir,
            controls=control_schedule,
            environment=environment_of_t,
            aircraft=aircraft,
        )
    except SimulationDivergenceError as exc:
        print(exc.report(), file=sys.stderr)
        return 2
    print(f"Aircraft 6-DOF scenario complete: {name}")
    print(f"Description: {config['description']}")
    print(f"Output directory: {out_dir}")
    print(f"Samples: {len(history.time_s)}")
    print(f"Initial condition: numerical trim at {initial_condition.condition.airspeed_m_s:.1f} m/s, "
          f"{initial_condition.condition.altitude_m:.0f} m.")
    print("Atmosphere: fixed 1,000 m reference conditions throughout the scenario.")
    if controller is None:
        print("Control mode: open-loop scheduled input response.")
    else:
        print("Control mode: sampled-data closed-loop feedback at the simulation timestep.")
        print("Reference channels are recorded in simulation.csv and simulation_summary.json.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a reproducible nonlinear 6-DOF demo scenario.")
    parser.add_argument("--scenario", choices=tuple(SCENARIO_CONFIGS), default="combined-demo")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory (defaults to outputs/ or outputs/<scenario>/).")
    parser.add_argument("--list-scenarios", action="store_true", help="List available demo scenarios and exit.")
    args = parser.parse_args(argv)
    if args.list_scenarios:
        for key, value in SCENARIO_CONFIGS.items():
            print(f"{key:24s} {value['duration_s']:5.1f} s  {value['description']}")
        return 0
    return run_scenario(args.scenario, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())

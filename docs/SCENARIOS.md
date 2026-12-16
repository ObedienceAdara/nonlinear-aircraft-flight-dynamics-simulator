# Demonstration scenarios

Run from the repository root after installing the project dependencies:

~~~bash
python main.py --list-scenarios
python main.py --scenario trim-hold
python main.py --scenario longitudinal-doublet
python main.py --scenario lateral-pulse
python main.py --scenario gust-response
python main.py --scenario combined-demo
python main.py --scenario closed-loop-altitude-hold
python main.py --scenario closed-loop-waypoint
~~~

Each run begins from the numerical straight-and-level trim of the generic demonstration aircraft at 55 m/s and 1,000 m. First-order surface actuators are initialized at the trim deflections. The atmosphere is held at its 1,000 m reference values. Unless an output path is supplied with --output-dir, results are written to outputs/<scenario-name>/; the default combined-demo retains the historical outputs/ path.

| Scenario | Duration | Control mode | Reference / excitation |
|---|---:|---|---|
| trim-hold | 20 s | Open loop | Trim controls held; equilibrium/numerical drift check |
| longitudinal-doublet | 40 s | Open loop | +1° elevator from 1–2 s, −1° from 2–3 s |
| lateral-pulse | 20 s | Open loop | +1° aileron from 1–2.5 s |
| gust-response | 40 s | Open loop | 5 m/s steady wind and deterministic one-minus-cosine gust |
| combined-demo | 40 s | Open loop | Original scheduled elevator, throttle, aileron and rudder inputs |
| closed-loop-altitude-hold | 55 s | Closed loop | +20 m altitude step, 55 m/s airspeed and northbound course |
| closed-loop-waypoint | 100 s | Closed loop | Three-leg local-NED route with interpolated altitude and airspeed references |

## Closed-loop control architecture

The controller is a sampled-data cascade. The longitudinal channel converts altitude error and climb rate into a bounded pitch command, then uses pitch error and pitch rate to command elevator. A separate airspeed PI term commands throttle. The lateral-directional channel converts wrapped ground-course error into a bounded bank command, then uses bank error and roll rate to command aileron. Rudder feedback damps sideslip and yaw rate.

The waypoint guidance is pure pursuit in the local horizontal NED plane. The first waypoint is the route anchor; the active leg points to the next waypoint. A lookahead point is projected along the active segment, while altitude and airspeed are linearly interpolated along that leg. The active waypoint advances when the aircraft enters the acceptance radius or passes the waypoint. This is a demonstration guidance law, not a certified route planner.

The controller is evaluated once per simulation interval and the resulting command is held across all four RK4 stages. This makes the controller update period explicit and prevents stateful integrators from being advanced four times per aircraft timestep. With an ActuatorSet, surface deflections are advanced once at the interval boundary and held for the same interval.

## Output and interpretation

Closed-loop runs export the same state, actuator and aerodynamic channels as other runs, plus reference_* columns in simulation.csv. The summary records altitude and airspeed tracking RMS errors and, for waypoint guidance, cross-track error and route-completion status.

The generic controller gains, aerodynamic coefficients, actuator characteristics and waypoint route are engineering demonstration assumptions. These scenarios verify implementation and provide repeatable software experiments; they do not establish handling qualities, flight safety, or suitability for a real aircraft. No wind-aware route planner, obstacle avoidance, navigation estimator, sensor failure model, envelope protection, or flight recovery system is included.

The original open-loop scenarios remain available. Large responses in combined-demo are prescribed-input responses, not controller tracking performance.

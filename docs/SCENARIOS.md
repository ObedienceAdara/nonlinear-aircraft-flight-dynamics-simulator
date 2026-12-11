# Demonstration scenarios

Run from the repository root after installing the project dependencies:

```bash
python main.py --list-scenarios
python main.py --scenario trim-hold
python main.py --scenario longitudinal-doublet
python main.py --scenario lateral-pulse
python main.py --scenario gust-response
python main.py --scenario combined-demo
```

Each run begins from the numerical straight-and-level trim of the generic demonstration aircraft at 55 m/s and 1,000 m. First-order surface actuators are initialized at the trim deflections. The atmosphere is held at its 1,000 m reference values. Unless an output path is supplied with `--output-dir`, results are written to `outputs/<scenario-name>/`; the default `combined-demo` retains the historical `outputs/` path.

| Scenario | Duration | Environment | Perturbation |
|---|---:|---|---|
| `trim-hold` | 20 s | Still air | Trim controls held; baseline equilibrium/numerical drift check |
| `longitudinal-doublet` | 40 s | Still air | +1° elevator from 1–2 s, −1° from 2–3 s |
| `lateral-pulse` | 20 s | Still air | +1° aileron from 1–2.5 s; rudder held at trim |
| `gust-response` | 40 s | 5 m/s steady NED wind and deterministic one-minus-cosine gust | Trim controls held; gust starts at 10 s and lasts 12 s, peak vector [0, 4, 2] m/s NED |
| `combined-demo` | 40 s | Same wind/gust as above | Original demonstration schedule: −1.5° elevator from 8–16 s, +3° aileron and +1° rudder from 18–26 s, +0.10 throttle from 12 s onward |

## Interpretation

These are **open-loop response experiments**. No autopilot, attitude-hold, waypoint controller, or recovery law is active. The control schedules are prescribed inputs, not feedback control. Consequently, large pitch/bank/altitude changes in the combined case should not be interpreted as tracking performance or stabilized flight.

Use `trim-hold` to check the equilibrium independently of disturbances, `longitudinal-doublet` for pitch/airspeed response, `lateral-pulse` for roll/yaw coupling, and `gust-response` for wind/gust response. Use `combined-demo` only when the interaction of the original scheduled inputs is the object of study.

The gust supplies both velocity and its analytic time derivative to the environment. The derivative is used when computing air-relative angle-of-attack rate; omitting it would make the α-dot calculation inconsistent during the gust ramp.

All parameter values remain generic demonstration assumptions, not identified properties of a particular aircraft. The 0.15 m CG-to-aerodynamic-reference offset and first-order actuator time constants/rate/position limits are illustrative.

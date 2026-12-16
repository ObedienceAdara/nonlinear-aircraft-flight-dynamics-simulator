# Aircraft 6-DOF Flight Dynamics Simulator

> A from-scratch nonlinear rigid-body aircraft flight-dynamics simulator in Python, built around six-degree-of-freedom equations of motion, quaternion attitude propagation, aerodynamic force/moment[...]

[![CI](https://github.com/ObedienceAdara/nonlinear-aircraft-flight-dynamics-simulator/actions/workflows/core.yml/badge.svg)](https://github.com/ObedienceAdara/nonlinear-aircraft-flight-dynamics-simulator) 
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2.x-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Project overview

This repository implements a configurable six-degree-of-freedom (6-DOF) aircraft flight-dynamics model (FDM) rather than a pre-built black-box flight simulator. The purpose is to keep the equation[...]

The formulation follows standard nonlinear rigid-body flight-dynamics practice. The primary formulation reference is Stevens, Lewis & Johnson, *Aircraft Control and Simulation*, 3rd ed. [1]. JSBSi[...]

The included aircraft is deliberately generic. This is an engineering-oriented simulation framework and learning/research platform, not a validated digital twin of a particular aircraft.

---

## What is being simulated?

The simulator propagates a coupled translational/rotational aircraft state:

$$
\mathbf{x} =
\begin{bmatrix}
N & E & D & u & v & w & p & q & r & q_0 & q_1 & q_2 & q_3
\end{bmatrix}^{T}
$$

where `N/E/D` are local North-East-Down position coordinates, `u/v/w` are body-axis velocities, `p/q/r` are body angular rates, and `q0...q3` form the attitude quaternion.

The core equations are

$$
m(\dot{\mathbf v}+\boldsymbol\omega\times\mathbf v)=\mathbf F
$$

$$
\mathbf I\dot{\boldsymbol\omega}+\boldsymbol\omega\times(\mathbf I\boldsymbol\omega)=\mathbf M
$$

$$
\dot{\mathbf q}=\frac{1}{2}\mathbf q\otimes\begin{bmatrix}0&p&q&r\end{bmatrix}^{T}
$$

and aerodynamic loads are driven by relative air velocity:

$$
\mathbf{V}_{\text{rel},\text{NED}} \;=\; \mathbf{V}_{\text{aircraft},\text{NED}} \;-\; \mathbf{V}_{\text{wind},\text{NED}} \; -\; \mathbf{V}_{\text{gust},\text{NED}}.
$$

The air-data layer then derives airspeed $V$, angle of attack $\alpha$, sideslip $\beta$, dynamic pressure $\bar q$, and Mach number $M$.

---

## Model architecture

```mermaid
flowchart LR
    A[Initial state] --> B[Aircraft state]
    C[Controls] --> D[Aerodynamics]
    E[Atmosphere] --> D
    F[Wind / gust] --> D
    G[Propulsion] --> H[Total forces & moments]
    D --> H
    I[Gravity] --> H
    B --> H
    H --> J[6-DOF equations of motion]
    J --> K[RK4 integrator]
    K --> B
    B --> L[Simulation history]
    L --> M[CSV / JSON]
    L --> N[Engineering plots]
```

The physical subsystems are intentionally separated so that individual models can be tested, replaced or increased in fidelity without rewriting the simulator.

### Core modules

| Module | Responsibility |
|---|---|
| `equations.py` | Nonlinear translational/rotational EOM and force/moment assembly |
| `state.py` | State, controls, geometry and environment definitions |
| `aero.py` | Aerodynamic coefficients, stability derivatives and loads |
| `propulsion.py` | Thrust and thrust-induced moments |
| `atmosphere.py` | Temperature, pressure, density and speed of sound |
| `gravity.py` | Normal-gravity approximation |
| `wind.py` | Deterministic gust and three-axis Dryden spectral shaping |
| `mathutils.py` | Quaternion/DCM operations and attitude utilities |
| `frames.py` | Body/NED transformations |
| `integrators.py` | RK4 time integration |
| `simulation.py` | Time marching and state-history capture |
| `reporting.py` | Engineering data export and visualization |
| `actuators.py` | Rate/position-limited actuator primitives |
| `geodesy.py` | WGS-84 local geodetic utilities |
| `trim.py` | Numerical steady-state trim solver |
| `linearize.py` | Central-difference local A/B matrices and linear response |
| `modes.py` | Longitudinal and lateral-directional mode classification |

---

## Aerodynamic model

The aerodynamic model uses a coefficient-build-up approach driven by angle of attack, sideslip, body-rate derivatives and control-surface deflections.

Representative longitudinal terms are of the form

$$
C_L=C_{L0}+C_{L_{\alpha}}\alpha+C_{L_{\delta_e}}\delta_e+C_{L_q}\frac{qc}{2V}
$$

$$
C_D=C_{D0}+C_{D_{\alpha}}\alpha+C_{D_{\alpha^2}}\alpha^2+C_{D_{\delta_e^2}}\delta_e^2.
$$

Lateral/directional behavior is represented through $C_Y$, $C_l$, and $C_n$ derivatives with respect to sideslip, angular rates, and control surfaces.

The nondimensional coefficients are converted to dimensional loads using dynamic pressure $\bar q$, wing reference area $S$, mean aerodynamic chord $c$, and wing span $b$.

Aerodynamic coefficient moments are interpreted about the aerodynamic reference point. VehicleGeometry.cg_to_ref_m is the body-axis vector from the centre of gravity to that point. Moments are shifted to the centre of gravity with $\mathbf M_{CG}=\mathbf M_{ref}+\mathbf r_{CG\rightarrow ref}\times\mathbf F_{aero}$.

The default demo's 0.15 m forward offset is an **illustrative modelling assumption**, not a value identified for a real aircraft. It is included to exercise the reference-point moment translation; changing it materially changes trim elevator. Keep a non-zero offset only when the aerodynamic coefficients are documented about that reference point and the CG/reference-point geometry supports it. If coefficients are already defined about the CG, use a zero offset to avoid double-counting the lever-arm moment.

This makes the architecture suitable for progressively replacing the generic derivative set with data from CFD, DATCOM, wind-tunnel testing or flight-test identification.

---

## Atmospheric and disturbance models

The environment layer includes:

- standard-atmosphere temperature, pressure, density and speed of sound;
- normal gravity;
- steady NED wind;
- finite-duration one-minus-cosine gusts;
- a reproducible three-axis Dryden spectral filter with configurable RMS intensities and length scales.

The default main.py case deliberately holds the atmosphere fixed at the standard-atmosphere condition for 1,000 m, even while altitude changes. The CSV and plots report that same environment instead of displaying altitude-varying ISA values that were not used by the dynamics. The aircraft is initialized from the numerical trim solver at 55 m/s, and the baseline controls and actuator positions start at that trim. Scheduled elevator, aileron, rudder, and throttle commands are increments from the trim baseline.

Deterministic time-dependent control and environment callbacks are evaluated at all four RK4 stages. With no actuator model, surface commands are stage-sampled; with an `ActuatorSet`, surface positions are updated once at the interval boundary and held through that interval, while throttle remains stage-sampled. Grid-aligned command transitions use the left limit at the preceding step's endpoint, then the new value at the next step's start. The default `main.py` scenario uses the deterministic `OneMinusCosineGust`; it does **not** instantiate `DrydenTurbulence`. Because Dryden is a discrete stateful filter, a future coupling should advance it once per turbulence interval and hold each generated sample through the RK4 stages.

The project-level demonstration deliberately includes a scheduled gust so the disturbance can be traced through the chain:

```text
wind / gust
    ↓
relative air velocity
    ↓
alpha / beta / dynamic pressure / Mach
    ↓
aerodynamic coefficients
    ↓
forces / moments
    ↓
6-DOF aircraft response
```

The stochastic class implements the standard first-order longitudinal and second-order lateral/vertical Dryden spectral shapes, with discrete-time state transitions and process-noise covariance. It does not automatically select MIL-F-8785C severity/altitude parameters, model angular turbulence, or claim certification-grade conformance. MIL-F-8785C remains a useful historical flying-qualities ref[...]

---

## Numerical method

The simulator uses classical fourth-order Runge-Kutta (RK4) integration. The attitude quaternion is renormalized after each step to control numerical drift.

Default project case:

```text
Simulation duration : 40.00 s
Integration step     : 0.02 s
Number of samples    : 2001
```

Run the complete case with:

```bash
python main.py
```

---

## Engineering results and visual diagnostics

A simulation run produces a complete machine-readable dataset and a visualization pack under `outputs/`:

```text
outputs/
├── simulation.csv
├── simulation_summary.json
├── flight_history.png
├── trajectory_3d.png
├── attitude.png
├── position_ned.png
├── velocity.png
├── angular_rates.png
├── aerodynamic_angles.png
├── aerodynamic_forces.png
├── aerodynamic_moments.png
├── control_inputs.png
├── atmospheric_state.png
├── wind_and_gust.png
├── propulsion.png
├── dynamic_pressure.png
├── mach_number.png
└── flight_path.png
```

### Technical plots

The output plots are intended as engineering diagnostics rather than decorative charts.

| Output | What it shows | Why it matters |
|---|---|---|
| `trajectory_3d.png` | 3-D North/East/Altitude trajectory | Overall translational response |
| `attitude.png` | Roll, pitch and yaw histories | Coupled rigid-body attitude response |
| `angular_rates.png` | $p$, $q$, $r$ | Rotational dynamics and damping |
| `aerodynamic_angles.png` | $\alpha$, $\beta$ | Aerodynamic operating condition |
| `aerodynamic_forces.png` | $F_x$, $F_y$, $F_z$ | Force-model response and sign checks |
| `aerodynamic_moments.png` | $M_x$, $M_y$, $M_z$ | Stability/control moment response |
| `control_inputs.png` | Aileron/elevator/rudder/throttle | Applied excitation/forcing history |
| `wind_and_gust.png` | Steady wind and gust components | Disturbance injection and timing |
| `dynamic_pressure.png` | $\bar q=\frac12\rho V^2$ | Aerodynamic loading level |
| `mach_number.png` | Mach number | Compressibility/flight-regime indicator |
| `flight_path.png` | Flight-path angle | Climb/descent behavior |

A useful workflow is to inspect the disturbance, aerodynamic state, loads and aircraft response together rather than judging the trajectory alone.

> **Reproducibility note:** generated PNG/CSV/JSON artifacts are intentionally ignored by Git so a clone starts clean. For a formal experiment or portfolio case study, selected result plots shoul[...]

---

## Example engineering questions the output can answer

Once the case has run, the exported data can be used to investigate questions such as:

- Does the aircraft respond in the expected direction to aileron, elevator and rudder inputs?
- Does the gust produce a measurable change in $\beta$ and lateral/directional loads?
- Do aerodynamic moments change consistently with the imposed control derivatives?
- Are the quaternion components remaining normalized?
- Are dynamic pressure and Mach number evolving consistently with airspeed and altitude?
- Does the aircraft remain numerically stable for the selected timestep?

These are model-verification questions, not evidence that the generic aircraft model is physically representative of a real vehicle.

---

## Reproducible setup

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

Run the verification suite with:

```bash
pytest
```

No external flight-simulation engine is required by the canonical implementation.


### Trim

The simulator now includes a reusable numerical trim solver built directly
on the canonical nonlinear model:

```python
from aircraft6dof import TrimCondition
from aircraft6dof.trim import trim

result = trim(
    aircraft,
    environment,
    TrimCondition(
        airspeed_m_s=55.0,
        altitude_m=1000.0,
        flight_path_rad=0.0,
    ),
)

print(result.summary())
```

The solver supports straight level flight, climb/descent, coordinated turns,
steady sideslip and straight-flight trims in steady wind. It uses a finite-
difference Jacobian and a damped Gauss-Newton step with backtracking, so the
trim calculation stays on top of the same `aircraft.derivative()` used by
the nonlinear simulator.

See [`docs/TRIM_AND_LINEARIZATION.md`](docs/TRIM_AND_LINEARIZATION.md) for
the conventions, solver details and current limitations.

### Linearization and flight-dynamics modes

The local linear model is built from the same nonlinear `aircraft.derivative()`
used by the simulator. It converts the quaternion operating point to a 12-state
Euler representation, then uses central finite differences to form the state
Jacobian \(A=\partial f/\partial x\) and control Jacobian \(B=\partial f/\partial u\).
`linearize_trim()` builds these matrices directly from a `TrimResult`.

```python
from aircraft6dof import TrimCondition, linearize_trim
from aircraft6dof.trim import trim
from aircraft6dof.modes import all_modes

operating_point = trim(aircraft, environment,
                       TrimCondition(airspeed_m_s=55.0, altitude_m=1000.0))
linear_model = linearize_trim(aircraft, environment, operating_point)
for name, mode in all_modes(linear_model).items():
    print(name, mode.describe())
```

The linear model exposes the full \(12\times12\) matrix `A`, the \(12\times4\)
matrix `B`, longitudinal and lateral subsystem slices, and an RK4 linear-response
simulator. Mode classification identifies short period, phugoid, Dutch roll,
roll subsidence and spiral roots when their eigenvalue patterns match those
standard modes. Euler-angle linearization is singular near pitch \(\pm90^\circ\);
the quaternion formulation remains the nonlinear simulation representation.

For the generic aircraft at 55 m/s and 1,000 m in still air, the current model
gives a Dutch-roll root near \(-0.893\pm3.634j\;\mathrm{s}^{-1}\), damping ratio
0.2385 and period 1.729 s. These are results for this generic parameter set,
not validation data for a real aircraft.

See [`docs/TRIM_AND_LINEARIZATION.md`](docs/TRIM_AND_LINEARIZATION.md) for details.

### External comparison with JSBSim

The optional comparison harness in `comparison/jsbsim/` compares this repository with JSBSim's Cessna 172 at a documented local operating point. It covers (1) rigid-body equations of motion with identical JSBSim-applied loads, (2) trim and locally linearized modes, and (3) time responses to small elevator, aileron and rudder inputs.

Install the optional dependency and run the experiment:

```bash
python -m pip install -e ".[dev,compare]"
pytest
python comparison/jsbsim/run_comparison.py
```

The run writes a Markdown report, a machine-readable summary and four engineering plots. The derived JSBSim aircraft XML is built at run time and ignored by Git to avoid redistributing source aircraft data. The repository's compact aerodynamic model is fitted locally to JSBSim coefficients, so this is a code-to-code comparison—not independent aerodynamic or real-aircraft validation. See the [comparison guide](comparison/jsbsim/README.md) and [validation plan](docs/VALIDATION.md) for assumptions and limits.

### Studies

`studies/adverse_yaw/` runs the same roll command twice, once with ailerons
only and once with a rudder tied to the aileron, and plots yaw rate, sideslip,
bank angle and the yaw-moment terms. It also checks the simulation against its
own linearized Dutch roll, roll and spiral modes. Run it from the repo root:

```bash
python studies/adverse_yaw/run_study.py
```

See `studies/adverse_yaw/README.md` for the setup, results and limitations.

---


---

## Verification vs. validation

A professional flight-dynamics workflow distinguishes **verification** from **validation**.

### Verification

Verification asks whether the software correctly implements the intended mathematics. The repository includes tests for items such as:

- DCM orthogonality and determinant;
- quaternion normalization;
- gravity-only behavior;
- zero-relative-speed aerodynamic behavior;
- deterministic gust timing and amplitude;
- reproducibility of the stochastic turbulence process;
- standard-atmosphere trends;
- deterministic RK4 behavior.

### Validation

Validation asks whether the mathematical model represents the physical aircraft/environment with adequate accuracy. That requires comparison against independent analytical solutions, published re[...]

Passing the unit tests does **not** mean the aircraft model is validated.

See [`docs/VALIDATION.md`](docs/VALIDATION.md) for the current roadmap. Reproducible open-loop and closed-loop scenarios are listed in [`docs/SCENARIOS.md`](docs/SCENARIOS.md) and can be run with `python main.py --scenario <name>`. The closed-loop examples include altitude/airspeed hold and pure-pursuit waypoint tracking; their reference histories and tracking metrics are exported with each run.

---

## Fidelity boundary

The current canonical model is a nonlinear rigid-body FDM with representative aerodynamic and propulsion parameters.

### Implemented

- six-degree-of-freedom rigid-body dynamics;
- local NED kinematics;
- quaternion attitude propagation;
- general inertia tensor handling;
- aerodynamic stability/control derivatives;
- dynamic pressure, Mach, angle-of-attack and sideslip calculations;
- thrust and thrust moment;
- atmosphere and gravity models;
- steady wind and deterministic gusts;
- Dryden-style stochastic shaping;
- RK4 integration;
- engineering data export and visualization;
- automated verification tests.

### Not yet a validated high-fidelity aircraft model

- full WGS-84 Earth rotation and transport-rate terms in the active EOM;
- aircraft-specific aerodynamic lookup tables over the full envelope;
- stall/post-stall aerodynamics;
- transonic/supersonic compressibility and wave-drag models;
- ground effect and unsteady aerodynamics;
- detailed engine/propeller performance maps;
- fuel burn and moving center of gravity;
- landing-gear/ground-contact dynamics;
- full actuator and sensor system simulation;
- validated flight-control laws;
- hardware-in-the-loop interfaces;
- reinforcement-learning environment wrappers.

These limitations are intentionally explicit so future fidelity upgrades can be measured rather than hidden.

---

## Repository structure

```text
.
├── main.py                    # Complete project-level simulation runner
├── pyproject.toml             # Package metadata and test configuration
├── requirements.txt           # Runtime/test dependencies
├── src/
│   └── aircraft6dof/          # Canonical FDM implementation
├── tests/                     # Verification tests
├── studies/
│   └── adverse_yaw/           # Adverse yaw study: aileron-only vs rudder-coordinated roll
├── comparison/
│   └── jsbsim/                # Controlled JSBSim comparison harness and results
├── docs/
│   ├── ARCHITECTURE.md           # Software and physical architecture
│   ├── EQUATIONS.md              # Equations and sign/frame conventions
│   ├── TRIM_AND_LINEARIZATION.md # Trim solver and later analysis notes
│   └── VALIDATION.md             # Verification/validation roadmap
└── outputs/                   # Generated local simulation results
```

The canonical tree contains one coherent FDM rather than separate tutorial/chapter implementations.

---

## Technical references

1. **Stevens, B. L., Lewis, F. L., & Johnson, E. N.** *Aircraft Control and Simulation: Dynamics, Controls Design, and Autonomous Systems*, 3rd ed., Wiley, 2015/2016. Primary reference for aircra[...]
   - https://onlinelibrary.wiley.com/doi/book/10.1002/9781119174882

2. **JSBSim Reference Manual.** Nonlinear 6-DOF flight-dynamics architecture and formulation reference.
   - https://jsbsim-team.github.io/jsbsim-reference-manual/
   - https://jsbsim-team.github.io/jsbsim-reference-manual/formulation/equations-of-motion-ii/

3. **U.S. Standard Atmosphere 1976**, NOAA/NASA/USAF/COESA. Reference atmosphere for temperature, pressure and density.
   - https://ntrs.nasa.gov/archive/nasa/casi.ntrs.nasa.gov/19770009539.pdf

4. **MIL-F-8785C**, *Flying Qualities of Piloted Airplanes*, 5 Nov 1980. Historical flying-qualities reference for future handling-quality work; listed as inactive by DLA ASSIST.
   - https://quicksearch.dla.mil/qsDocDetails.aspx?ident_number=7180

5. **NASA CR-1998-206937**, *Implementation and Testing of Turbulence Models for the F18-HARV Simulation*. Useful background for future full Dryden turbulence implementation and verification.

---

## Development roadmap

```text
Current
  │
  ▼
Nonlinear rigid-body 6-DOF FDM
(with trim solver, linearization/mode analysis, first-order actuators,
 and a JSBSim code-to-code comparison already implemented)
  │
  ├── Aircraft-specific aerodynamic databases
  ├── Propulsion performance maps
  ├── Higher-fidelity aircraft data and independent validation
  ├── Full turbulence / environmental models
  ├── Higher-order actuator and sensor models
  ├── Flight-control laws
  ├── Independent reference-case validation
  ├── RL / autonomy interfaces
  └── Hardware-in-the-loop / real-time execution
```

The engineering objective is straightforward: expose the physics, expose the assumptions, verify the implementation, then add fidelity in measurable layers.

---

## License

MIT License. See [`LICENSE`](LICENSE).

# Comparison with JSBSim

This comparison exercises the simulator against JSBSim's Cessna 172 at one documented operating point. It separates three questions:

1. **Equations of motion:** given JSBSim's own applied loads, do the rigid-body accelerations, kinematics, and frames agree after accounting for the Earth-rotation terms omitted by this repository?
2. **Trim and local modes:** when the repository's compact aerodynamic model is fitted locally to JSBSim's coefficients, do trim and linearized mode estimates agree?
3. **Time response:** do both models respond similarly to the same small elevator, aileron, and rudder perturbations?

The generated report is `results/REPORT.md`; numeric data and the compared matrices are in `results/summary.json`. The report includes SI-valued maximum and RMS residuals as well as percentage errors normalized by the reference maneuver's peak change.

## Run

Install the optional dependency and run the suite:

```bash
python -m pip install -e ".[dev,compare]"
pytest
python comparison/jsbsim/run_comparison.py
```

The script typically takes tens of seconds. It writes four plots, the machine-readable summary, and the Markdown report to `comparison/jsbsim/results/`. The runtime-generated aircraft XML is written under `comparison/jsbsim/build/` and is ignored by Git.

## Fair-comparison design

The stock JSBSim `c172x` model includes a propulsion system, flight-control logic, autopilot/system files, and asymmetric payload details. The harness creates a controlled runtime copy with a symmetric payload, direct surface-angle inputs, and fixed thrust applied through the **payload-loaded** centre of gravity. The loaded CG is recomputed from the empty-aircraft weight/CG and the replacement 686 lb payload; the nominal source empty CG is not reused. It retains the stock aerodynamic database. The derived aircraft XML and aircraft data are not committed.

The compact model now deploys the fitted CL_adot and Cm_adot derivatives using alpha_dot_hat = alpha_dot*c/(2V). Alpha-dot is computed kinematically from air-relative body velocity and acceleration, and the CL_adot force feedback is solved algebraically because lift changes the acceleration used in the alpha-dot calculation. Time-varying NED wind/gust acceleration is included in that derivative. The Cl model also includes Cl_r_alpha*alpha*r_hat to represent the documented alpha dependence of JSBSim's Cl_r table near the trim point. Both extensions are local linear approximations; neither is a full aerodynamic lookup table or unsteady aerodynamic state model.

The fit report provides an ablation with alpha-dot removed from the applied coefficient set, plus the alpha-dot-disabled JSBSim reference A/B run. In that A/B run the repository coefficient set is held fixed so only the reference model changes. Drag fitting includes the fitted CD_alpha2 term and an explicit CD_abs_beta term that the simulator applies; a separate ablation scores the fit without the sideslip-drag term.

The reference condition is straight, level flight at **55 m/s and 1,000 m**, at the equator with heading north, in still air. This choice makes Coriolis acceleration zero in the straight reference case. The repository's active equations do not include full rotating-Earth terms, so Level 1 reports raw differences and differences after an analytical correction. Translational acceleration is corrected for rotating-Earth terms, and angular acceleration is transformed between the repository's inertial convention and JSBSim's ECEF-relative PQR convention. Levels 2 and 3 use the corresponding effective gravity.

## Outputs

| File | Purpose |
|---|---|
| `make_model.py` | Builds the controlled runtime JSBSim aircraft definition |
| `jsb.py` | Wraps JSBSim with SI inputs/outputs |
| `identify_aero.py` | Samples JSBSim and fits the repository's coefficient structure |
| `models.py` | Builds the repository model with matched mass properties and environment |
| `compare.py` | Runs EOM, trim/mode, and time-response comparisons |
| `plots.py`, `report.py` | Writes engineering plots and the report |
| `run_comparison.py` | Orchestrates the complete run |
| `results/summary.json` | Detailed numeric outputs including A/B matrices and error metrics |


## Status of the checked-in result snapshot

The files in `results/` are a historical snapshot from 25 October 2026 and predate later corrections to the comparison harness. Do not treat their numerical tables as current. The latest successful comparison is run [48767944036](https://github.com/ObedienceAdara/nonlinear-aircraft-flight-dynamics-simulator/actions/runs/48767944036) (11 December 2026). The CI artifacts named `fdm-validation-results-py3.11` and `fdm-validation-results-py3.12` contain the current report, summary, and plots. That run reports phugoid natural frequencies of 0.202451 rad/s (JSBSim) and 0.204669 rad/s (repository), a +1.10% repository-reference difference.

## Interpretation and limits

This is a **code-to-code comparison**, not evidence that either model reproduces a real aircraft. The comparison uses JSBSim-derived coefficients and one local flight condition. The coefficient fit does not represent behavior across the flight envelope. The repository model now applies compact, locally identified alpha-dot-dependent CL and Cm derivatives. These terms improve the single-condition comparison but are not a general unsteady-aerodynamics correction or an envelope-wide model.

No conclusion is made about stall, post-stall behavior, large control inputs, other aircraft, wind-tunnel accuracy, or flight-test validity. A credible validation campaign needs independent aircraft data, sensitivity studies, broader flight conditions, and documented acceptance criteria.

## Licensing

JSBSim's software and aircraft-data licensing is distinct from this repository's MIT license. The source C172 definition is loaded from the installed JSBSim package and transformed at runtime; the derived XML is not redistributed in this repository. The committed report and plots are experiment outputs, not copies of the source aircraft data.

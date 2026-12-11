"""Render a Markdown report from the generated comparison summary."""
from __future__ import annotations
from pathlib import Path
ORDER=("short_period","phugoid","dutch_roll","roll_subsidence","spiral")
NAMES={"short_period":"Short period","phugoid":"Phugoid","dutch_roll":"Dutch roll","roll_subsidence":"Roll subsidence","spiral":"Spiral"}
def _pct(a,b): return f"{100*(b-a)/a:+.1f}%" if a else "n/a"
def _mode_rows(a,b):
 out=[]
 for k in ORDER:
  x,y=a[k],b[k]
  if abs(x["im"])>1e-9:
   out.append(f"| {NAMES[k]} | {x['wn_rad_s']:.3f} | {y['wn_rad_s']:.3f} | {_pct(x['wn_rad_s'],y['wn_rad_s'])} | {x['zeta']:.3f} | {y['zeta']:.3f} |")
  else: out.append(f"| {NAMES[k]} | {x['re']:+.4f} 1/s | {y['re']:+.4f} 1/s | {_pct(x['re'],y['re'])} | — | — |")
 return "\n".join(out)
SIGNAL_UNITS = {
 "u":"m/s (body-axis forward velocity)", "v":"m/s", "w":"m/s",
 "p":"rad/s", "q":"rad/s", "r":"rad/s",
 "phi":"rad", "theta":"rad", "psi":"rad", "alpha":"rad", "beta":"rad",
 "altitude":"m",
}
SIGNAL_LABELS = {
 "u":"u — body-axis forward velocity", "v":"v — lateral body velocity",
 "w":"w — vertical body velocity", "p":"p — roll rate", "q":"q — pitch rate",
 "r":"r — yaw rate", "phi":"roll angle", "theta":"pitch angle",
 "psi":"heading angle", "alpha":"angle of attack", "beta":"sideslip angle",
 "altitude":"altitude",
}
def _case_rows(cases):
 out=[]
 for key,case in cases.items():
  for i,(signal,e) in enumerate(case["errors"]["primary"].items()):
   out.append(
    f"| {case['label'] if i==0 else ''} | {SIGNAL_LABELS.get(signal,signal)} "
    f"| {SIGNAL_UNITS.get(signal,'SI')} | {e['max_abs_diff']:.3e} "
    f"| {e['rms_diff']:.3e} | {e['max_diff_pct_of_peak']:.1f}% "
    f"| {e['rms_diff_pct_of_peak']:.1f}% |"
   )
 return "\n".join(out)

def write(summary:dict,path:Path)->None:
 l1=summary["level1_equations_of_motion"]; stock=summary["stock"]; diag=summary["alpha_dot_terms_off"]
 fq=stock["fit_quality"]; rec=stock["reconstruction"]; mp=stock["mass_properties"]
 tr=stock["level2"]["trim"]; js=stock["level2"]["modes_jsbsim"]; rp=stock["level2"]["modes_repo"]
 phj=js["phugoid"]["wn_rad_s"]; phr=rp["phugoid"]["wn_rad_s"]
 phjd=diag["level2"]["modes_jsbsim"]["phugoid"]["wn_rad_s"]
 phrd=diag["level2"]["modes_repo"]["phugoid"]["wn_rad_s"]
 raw=l1["max_abs_error_raw"]
 corr=l1.get("max_abs_error_after_frame_corrections",
             l1["max_abs_error_after_earth_rotation"])
 raw_angular=l1.get("max_abs_angular_error_raw_rad_s2",raw[3:6])
 corrected_angular=l1.get("max_abs_angular_error_after_frame_correction_rad_s2",corr[3:6])
 diagnostic=fq["diagnostics"]
 fitted_coefficients=stock["fitted_coefficients"]
 spiral_diag=stock["level2"].get("lateral_spiral_diagnostic")
 rate_js=stock["level2"].get("local_aero_rate_derivatives_jsbsim")
 rate_repo=stock["level2"].get("local_aero_rate_derivatives_repo")
 if rate_js is None or rate_repo is None:
  rate_rows="| Not available | Historical snapshot predates direct p/r derivative diagnostics | — | — |"
 else:
  rate_pairs=(
   ("Cl_beta","Cl_beta","Cl_beta"),
   ("Cl_p","Cl_p","Cl_p"),
   ("Cl_r","Cl_r","Cl_r_at_trim"),
   ("Cl_r_alpha","Cl_r_alpha_finite_difference","Cl_r_alpha"),
   ("Cn_beta","Cn_beta","Cn_beta"),
   ("Cn_p","Cn_p","Cn_p"),
   ("Cn_r","Cn_r","Cn_r"),
   ("CY_beta","CY_beta","CY_beta"),
   ("CY_p","CY_p","CY_p"),
   ("CY_r","CY_r","CY_r"),
  )
  rate_rows=chr(10).join(
   f"| {label} | {rate_js[js_key]:+.5f} | {rate_repo[repo_key]:+.5f} | "
   f"{rate_repo[repo_key]-rate_js[js_key]:+.5f} |"
   for label,js_key,repo_key in rate_pairs
  )
 if spiral_diag is None:
  spiral_rows="| Not available | Historical snapshot predates lateral A-matrix sensitivity diagnostics | — | — | — |"
 else:
  spiral_rows="\n".join(
   f"| {x['entry']} | {x['jsbsim']:+.6f} | {x['repo']:+.6f} | "
   f"{x['jsbsim_minus_repo']:+.6f} | {x['first_order_spiral_shift_per_s']:+.6e} |"
   for x in spiral_diag["dominant_entries"]
  )
 fits=[]
 for k in ("CL","CD","CY","Cl","Cm","Cn"):
  alpha_dot_score=fq[k].get("r_squared_without_alpha_dot_same_coefficients")
  beta_score=diagnostic.get("CD_r_squared_without_abs_beta") if k=="CD" else None
  extra=(f"{alpha_dot_score:.5f}" if alpha_dot_score is not None
         else f"{beta_score:.5f}" if beta_score is not None else "—")
  fits.append(f"| {k} | {fq[k]['r_squared']:.5f} | {extra} | {fq[k]['rms_residual']:.2e} |")
 fits="\n".join(fits)
 alpha_dot_notes=(
  f"CL_q: q-only fit {diagnostic.get('CL_q_only_fit', fitted_coefficients['CL_q']):.3f}; "
  f"alpha-dot-adjusted partial derivative {diagnostic.get('CL_q_alpha_dot_adjusted', fitted_coefficients['CL_q']):.3f}; "
  f"deployed CL_adot = {fitted_coefficients.get('CL_adot', 0.0):.3f}. "
  f"Cm_q: q-only fit {diagnostic.get('Cm_q_only_fit', fitted_coefficients['Cm_q']):.3f}; "
  f"alpha-dot-adjusted partial derivative {diagnostic.get('Cm_q_alpha_dot_adjusted', fitted_coefficients['Cm_q']):.3f}; "
  f"deployed Cm_adot = {fitted_coefficients.get('Cm_adot', 0.0):.3f}."
 )
 text=f"""# Repository vs JSBSim: Cessna 172 comparison

Generated by run_comparison.py. This is a code-to-code comparison, **not independent validation against a real aircraft**.

**Condition:** {summary['condition']['airspeed_m_s']:.0f} m/s, {summary['condition']['altitude_m']:.0f} m, equator, heading north, still air.  
**Configuration:** {summary['condition']['jsbsim_model']}.  
**Mass / wing:** {mp['mass_kg']:.1f} kg / {mp['wing_area_m2']:.2f} m²; span {mp['wing_span_m']:.2f} m.

## What is compared

The harness compares (1) rigid-body equations using identical JSBSim-applied loads, (2) trim and local modes, and (3) time responses to small elevator, aileron and rudder perturbations. The repository aerodynamic derivatives are locally identified from JSBSim's C172 database. This is an implementation comparison; it does not independently validate either aerodynamic model or establish real-aircraft accuracy.

## Level 1 — equations of motion and frames

The same JSBSim loads were evaluated at {l1['samples']} randomized states. Raw maximum translational-acceleration errors were {raw[0]:.3e}, {raw[1]:.3e} and {raw[2]:.3e} m/s². After the translational rotating-Earth correction and the angular ECEF/inertial-frame correction, the residuals were {corr[0]:.2e}, {corr[1]:.2e} and {corr[2]:.2e} m/s² for translation and {corr[3]:.2e}, {corr[4]:.2e} and {corr[5]:.2e} rad/s² for angular acceleration.

Raw angular-acceleration discrepancies are {max(raw_angular):.2e} rad/s² at worst; after the explicit frame transform the maximum is {max(corrected_angular):.2e} rad/s². JSBSim integrates PQR relative to ECEF but evaluates the rotational dynamics using the total inertial angular velocity. A translation-only Earth-rate correction is not sufficient to compare these derivatives.

## Local aerodynamic fit

The **Applied-model R²** uses predictors and coefficient values now implemented by the nonlinear model. The alternate column reports the same fitted CL/Cm coefficients with alpha-dot omitted, and the CD fit with CD_abs_beta removed.

| Channel | Applied-model R² | Reduced-model / ablation R² | RMS coefficient residual |
|---|---:|---:|---:|
{fits}

{alpha_dot_notes}

### Physical alpha-dot implementation

The fitted alpha-dot derivatives are now deployed, not merely retained as diagnostics. The coefficient terms use the JSBSim nondimensionalization:

```text
alpha_dot_hat = alpha_dot * c_bar / (2 V)
CL = ... + CL_adot * alpha_dot_hat
Cm = ... + Cm_adot * alpha_dot_hat
```

The kinematic rate is evaluated from the air-relative body velocity and acceleration:

```text
alpha_dot = (u_air*w_dot_air - w_air*u_dot_air) / (u_air**2 + w_air**2)
```

Lift depends on alpha-dot, while alpha-dot depends on the acceleration produced by lift. The implementation therefore solves this scalar feedback algebraically for the current state instead of estimating alpha-dot by finite differences or applying a one-step lag. Time-varying wind/gust acceleration is included in the air-relative acceleration derivative. JSBSim's C172 XML uses CL_adot = 1.7 and Cm_adot = -5.2 at this operating point; the identified deployed values are CL_adot = {fitted_coefficients.get('CL_adot', 0.0):.3f} and Cm_adot = {fitted_coefficients.get('Cm_adot', 0.0):.3f}. The regression also estimates Cl_r_alpha = {fitted_coefficients.get('Cl_r_alpha', 0.0):.3f}, representing the alpha dependence of roll moment due to yaw rate.

With alpha-dot applied, the aerodynamic reconstruction RMS pitching-moment error is {rec['moment_rms_Nm'][1]:.2f} N·m; setting both unsteady coefficients to zero increases it to {rec.get('moment_rms_without_alpha_dot_Nm', [0.0, 0.0, 0.0])[1]:.2f} N·m. The corresponding vertical-force RMS errors are {rec['force_rms_N'][2]:.2f} N with alpha-dot and {rec.get('force_rms_without_alpha_dot_N', [0.0, 0.0, 0.0])[2]:.2f} N without it. This is the direct load-reconstruction evidence for the missing pitch-rate physics.

The fitted absolute-sideslip drag coefficient CD_abs_beta = {fitted_coefficients.get('CD_abs_beta', 0.0):.3f} remains part of the deployed model and its applied-model R² ({fq['CD']['r_squared']:.5f}); removing it drops R² to {diagnostic.get('CD_r_squared_without_abs_beta', fq['CD']['r_squared']):.5f}. The drag model also fits CD_alpha2 ({fitted_coefficients.get('CD_alpha2', 0.32):.4f}) instead of inheriting the class default. Total load-reconstruction RMS values are {rec['force_rms_N'][0]:.1f}/{rec['force_rms_N'][1]:.1f}/{rec['force_rms_N'][2]:.1f} N for body-axis forces and {rec['moment_rms_Nm'][0]:.1f}/{rec['moment_rms_Nm'][1]:.1f}/{rec['moment_rms_Nm'][2]:.2f} N·m for roll/pitch/yaw moments.

## Level 2 — trim and local modes

| Quantity | JSBSim | Repository | Difference |
|---|---:|---:|---:|
| Angle of attack | {tr['jsbsim']['alpha_deg']:.3f}° | {tr['repo']['alpha_deg']:.3f}° | {tr['repo']['alpha_deg']-tr['jsbsim']['alpha_deg']:+.3f}° |
| Elevator | {tr['jsbsim']['elevator_deg']:.3f}° | {tr['repo']['elevator_deg']:.3f}° | {tr['repo']['elevator_deg']-tr['jsbsim']['elevator_deg']:+.3f}° |
| Thrust | {tr['jsbsim']['thrust_N']:.1f} N | {tr['repo']['thrust_N']:.1f} N | {tr['repo']['thrust_N']-tr['jsbsim']['thrust_N']:+.1f} N |

| Mode | JSBSim omega_n / root | Repository omega_n / root | Difference | JSBSim zeta | Repository zeta |
|---|---:|---:|---:|---:|---:|
{_mode_rows(js,rp)}

The stock-fit model phugoid is {phj:.4f} rad/s (JSBSim) versus {phr:.4f} rad/s (repository). In the alpha-dot-disabled JSBSim run, the reference phugoid is {phjd:.4f} rad/s while the repository model is kept unchanged at {phrd:.4f} rad/s. This is a reference-model ablation: the same deployed repository coefficients are used for both runs. It is not a matched-model comparison for the disabled reference. The independently refitted no-alpha-dot coefficients are retained in summary.json for diagnosis only.

### Spiral-mode matrix diagnosis

The spiral root is a real, slow eigenvalue of the lateral block [v, p, r, phi]. The comparison records the complete JSBSim-minus-repository lateral A-matrix difference and a first-order left/right eigenvector sensitivity decomposition in summary.json. The six largest local contributions are:

| Lateral A-matrix entry | JSBSim | Repository | Difference | First-order spiral-root shift (1/s) |
|---|---:|---:|---:|---:|
{spiral_rows}

The sensitivity is evaluated about the repository's spiral eigenvalue and is only a first-order local decomposition. It identifies which Jacobian entries account for the root shift; it is not a substitute for nonlinear maneuver comparison or validation at additional operating points.

### Direct aerodynamic rate-derivative check

The local aerodynamic coefficient Jacobian is independently estimated by finite-differencing JSBSim loads around the trim with small body p/r perturbations. It includes the aerodynamic reference-point force-to-moment transfer already present in JSBSim's applied loads.

| Derivative | JSBSim finite difference | Repository fit | Repository - JSBSim |
|---|---:|---:|---:|
{rate_rows}

This comparison distinguishes a coefficient-identification mismatch from a difference introduced later by inertia coupling and the rigid-body Jacobian. Cl_r and Cl_r_alpha are especially relevant to A[p,r]; Cn_r checks the smaller yaw-moment contribution through the nonzero Ixz term.

## Level 3 — time responses

The table reports **absolute errors in the listed units** and percentages of the **peak change** in each JSBSim reference signal. A percentage is not a percentage of the aircraft's nominal speed, altitude, or angle; it uses the peak maneuver excursion as its denominator.

| Input | Signal | Error units | Maximum absolute error | RMS absolute error | Max / peak change | RMS / peak change |
|---|---|---|---:|---:|---:|---:|
{_case_rows(stock['level3'])}

Here, u is the forward body-axis velocity component, not total airspeed. Absolute errors are essential when the maneuver's reference excursion is small. Maximum pointwise error is also more sensitive to timestep-grid alignment and phase than RMS error, so it should not be interpreted alone.

## Figures

- modes_s_plane.png — eigenvalues for stock JSBSim, the repository, and the diagnostic alpha-dot-disabled model.
- time_elevator_doublet.png — elevator doublet and residual histories.
- time_aileron_pulse.png — aileron pulse and residual histories.
- time_rudder_pulse.png — rudder pulse and residual histories.

## Limits

- One local operating point and small control inputs; no stall, post-stall, high-angle, turning, or envelope-wide tests.
- The repository derivatives are identified from JSBSim, not wind-tunnel or flight-test data.
- The repository's active equations remain flat-Earth and non-rotating; Level 1 analytically corrects frame terms for this comparison only.
- The source C172 data retain their upstream license; derived XML is generated locally and is not committed.

## Reproduce

    python -m pip install -e ".[dev,compare]"
    pytest
    python comparison/jsbsim/run_comparison.py
"""
 path.write_text(text,encoding="utf-8")

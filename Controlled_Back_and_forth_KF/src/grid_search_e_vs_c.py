"""
grid_search_e_vs_c.py
------------------------
Implements the (eX, eS, er) x c grid against the paper's true system
(X0=0.05, S0=1.1, r=0.4, duration=20.0).

Only P0 is optimized/swept. Q and R are FIXED throughout.

Every run creates a fresh timestamped folder under grid_e_vs_c_results/ and
saves raw/summary/c-star CSVs, a settings.json snapshot, AND all 5
visualizations (via plot_grid_search.py) into that same folder -- so each
run's data and plots stay bundled together rather than overwriting a shared
set of output files.

OUTCOME TAXONOMY (converged/diverged/inconclusive) is a priority-ordered,
mutually-exclusive classification per run:
    1. failure_reason is not None (incl. state-collapse aborts) -> diverged
    2. sustained convergence achieved                            -> converged
    3. final relative error >= 1.0                                -> diverged
    4. otherwise                                                   -> inconclusive

COLLAPSE HANDLING (detect-and-abort, not freeze-and-continue): if the state
or covariance goes non-finite, or X/S drops below kalman_filter.py's real
1e-12 floor, the realization is immediately aborted and recorded as
outcome="diverged", failure_reason="state collapsed: <specific trigger>".
This is scientifically cleaner than an earlier version that tried to detect
collapse and continue by freezing/copying the state forward: that approach
had a threshold bug (freezing far too eagerly, well before the real floor)
that could terminate real integration prematurely. Aborting outright means a
collapsed run never contributes a possibly-misleading final_r to RMSE or
convergence statistics -- "for this prior and this P0, the EKF became
numerically unstable" is itself a valid, reportable result, not swept under
a shortcut.

Run:
    python grid_search_e_vs_c.py             # checkpoint
    python grid_search_e_vs_c.py --full       # full grid
    python grid_search_e_vs_c.py --full --reset-covariance
                                              # restore P0 before every pass
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

from utils.config import config
from utils.units import create_unit_registry
from utils.helpers import simulate_growth, system_and_observer_condition
from data.timeseries import TimeSeries
from models.system import State
from models.kalman_filter import ExtendedKalmanObserver
from models.forward_backward import ForwardBackwardObserver

from plot_grid_search import plot_heatmap, plot_rmse_vs_c, plot_ols_vs_ekf

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

u = create_unit_registry()

# (eX, eS, eR) tuples -- guess_i = true_i * (1 + e_i). Systematic full
# factorial (per feedback), but with a SMALLER level set than the reviewer's
# suggested 9 levels: 9^3=729 combos x 30 c-values x 50 realizations =
# 1,093,500 EKF runs -- not achievable. This uses 4 levels (including
# negative = underestimate, and 0 = perfect guess as a sanity-check
# baseline) for 4^3=64 combos. Adjust LEVELS directly for a different
# tradeoff -- combinatorics below update automatically.
LEVELS = [-0.5, 0.0, 0.5, 2.0]
E_LEVELS_FULL = list(product(LEVELS, repeat=3))
E_LEVELS_CHECKPOINT = [(0.50, 0.50, 0.50)]

# Per feedback: systematic log-spaced sweep instead of a manual list.
# Cast to native Python floats -- np.logspace returns numpy.float64, which
# json.dump() (used for the settings snapshot) cannot serialize; this would
# otherwise crash AFTER the full run completes, at the very last step.
C_SCALES_FULL = [float(c) for c in np.logspace(-7, 7, 30)]
C_SCALES_CHECKPOINT = [1e-2, 1.0, 100.0]

CONVERGENCE_THRESHOLD = 0.10
CONSECUTIVE_STEPS_REQUIRED = 20
DIVERGENCE_THRESHOLD = 1.0     # final relerr >= this = diverged

BASE_SEED = 42
# Reviewer suggested 50 (for publication-grade CIs). Compromise: 30.
# 64 combos x 30 c-values x 30 realizations = 57,600 EKF runs -- already
# large; going to 50 would be 96,000. Adjust based on how the checkpoint
# timing looks before committing to --full.
N_REALIZATIONS_FULL = 30
N_REALIZATIONS_CHECKPOINT = 3

# Per feedback issue 2: Q is fixed throughout THIS run (single value below),
# but structured as a list so extending to the reviewer's recommended
# follow-up 2D (P0, Q) sweep -- if EKF still loses after the observation-
# model fix -- is a one-line change (add more values here) rather than a
# rewrite. Not swept in this run; kept to a single value to keep this run's
# scope matched to what's stated in the module docstring ("only P0 is
# optimized/swept").
Q_SCALES = [1e-4]


def _growth_ode(t, state, r):
    X, S = state
    return [r * X * S, -r * X * S]


def ols_growth_curve_fair(time, X_obs, guess_x0, guess_s0, guess_r):
    """Batch Maximum Likelihood (nonlinear least squares), fitting X0, S0, r
    jointly -- same unknowns AND same starting guess as the EKF. This is a
    fair comparison of two different ALGORITHMIC PARADIGMS (batch/global
    optimization vs. sequential/recursive Bayesian filtering) given IDENTICAL
    information, not an attempt to make them the same algorithm -- that
    distinction is inherent to the research question itself.
    """
    def residuals(params):
        x0, s0, r = params
        if x0 <= 0 or s0 <= 0 or r <= 0:
            return 1e10
        sol = solve_ivp(_growth_ode, t_span=(time[0], time[-1]), y0=[x0, s0],
                         args=(r,), t_eval=time, method="LSODA")
        if not sol.success:
            return 1e10
        X_pred = np.clip(sol.y[0], 1e-12, None)
        X_obs_safe = np.clip(X_obs, 1e-12, None)
        return float(np.sum((np.log(X_pred) - np.log(X_obs_safe)) ** 2))
    result = minimize(residuals, x0=[guess_x0, guess_s0, guess_r], method="Nelder-Mead",
                       options={"maxiter": 8000, "xatol": 1e-8})
    if not result.success:
        logger.warning(f"OLS/batch-MLE did NOT converge (guess=[{guess_x0:.4g},"
                       f"{guess_s0:.4g},{guess_r:.4g}]): {result.message}")
    return float(result.x[2]), bool(result.success)


def build_scaled_covariance(guess_mags, scale):
    mags = np.where(np.abs(guess_mags) < 1e-8, 1e-8, guess_mags)
    return scale * np.diag(mags**2)


def build_ground_truth():
    if config["mobspy"]["model_choice"] != "exponential":
        raise RuntimeError("config.yaml mobspy.model_choice must be 'exponential'.")
    observer_initial_state, simulation_mode, base_duration, rate_constant, s0, x0, ks = (
        system_and_observer_condition(u)
    )
    true_r = float(rate_constant.magnitude)
    true_x0 = float(x0.magnitude)
    true_s0 = float(s0.magnitude)

    unit_x0 = observer_initial_state[0].units
    unit_s0 = observer_initial_state[1].units
    unit_r = observer_initial_state[2].units

    logger.info(f"TRUE: X0={true_x0}, S0={true_s0}, r={true_r}, duration={base_duration}")
    logger.info("Guesses computed as true*(1+e_i) per-state -- config.yaml's "
                "kalman_filter.X0/S0/r0 are NOT used by this script.\n")

    return (simulation_mode, base_duration, rate_constant, s0, x0, ks,
            true_r, true_x0, true_s0, unit_x0, unit_s0, unit_r)


def build_guess_state(true_x0, true_s0, true_r, e, unit_x0, unit_s0, unit_r):
    eX, eS, eR = e
    guess_x0 = true_x0 * (1 + eX)
    guess_s0 = true_s0 * (1 + eS)
    guess_r = true_r * (1 + eR)
    # Per feedback: LEVELS currently bottoms out at -0.5 (guess=0.5*true,
    # safely positive), but assert explicitly so extending LEVELS to <= -1.0
    # in the future fails loudly (negative biomass) instead of silently
    # producing nonsense.
    assert guess_x0 > 0, f"guess_x0={guess_x0:.4g} <= 0 (eX={eX}); LEVELS must keep 1+e_i > 0"
    assert guess_s0 > 0, f"guess_s0={guess_s0:.4g} <= 0 (eS={eS}); LEVELS must keep 1+e_i > 0"
    assert guess_r > 0, f"guess_r={guess_r:.4g} <= 0 (eR={eR}); LEVELS must keep 1+e_i > 0"
    guess_state = State([guess_x0 * unit_x0, guess_s0 * unit_s0, guess_r * unit_r])
    guess_mags = np.array([guess_x0, guess_s0, guess_r])
    return guess_state, guess_mags


def _combo_label(e_tuple) -> str:
    """Human-readable label for an (eX,eS,eR) tuple, used as the guess-axis
    label in all 5 plots (plot_grid_search.py looks for a 'combo' column)."""
    eX, eS, eR = e_tuple
    return f"X={eX:g},S={eS:g},r={eR:g}"


def generate_trajectory(base_duration, rate_constant, s0, x0, ks, simulation_mode, seed):
    np.random.seed(seed)
    exp_time, exp_s, exp_x, sys = simulate_growth(
        u=u, rate_constant=rate_constant, x0=x0, s0=s0, duration=base_duration,
        simulation_mode=simulation_mode, ks=ks, apply_noise=True,
    )
    return exp_time, exp_s, exp_x, sys


def run_ekf_full(sys, timeseries, guess_state, P0, Q, R_scale, bf_count,
                 reset_covariance=False):
    """Detect-and-abort collapse handling. If, after any step, the state or
    covariance is non-finite, or X/S has dropped below kalman_filter.py's
    real floor (1e-12), immediately abort this realization rather than
    silently continuing with a frozen/degenerate state.

    This is scientifically cleaner than the earlier 'freeze and copy the
    same state forward' shortcut: a collapsed run no longer contributes a
    possibly-misleading final_r to RMSE/convergence statistics -- it's
    reported as its own outcome (diverged, failure_reason='state collapsed'
    with the specific trigger noted), which is itself a meaningful result:
    "for this prior and this P0, the EKF became numerically unstable." It
    also prevents the next step's solve_ivp call from ever seeing a
    degenerate/non-finite y0 -- the abort happens one step earlier, before
    that failure mode can occur at all.

    reset_covariance: the observer resets the STATE to the initial guess
    between passes but keeps the covariance P from the previous pass, so by
    the final pass P0 has little influence left. True restores P0 before every
    pass, so the final pass really starts from (guess, P0). False (default)
    keeps the original behavior.
    """
    R = R_scale * np.eye(1)
    obs = ExtendedKalmanObserver(
        sys=sys, initial_state=guess_state, timeseries=timeseries,
        params={"log_observation": True}, Q=Q, R=R, P=P0,
    )
    fb = ForwardBackwardObserver(obs=obs, n=bf_count, max_steps=bf_count * (len(timeseries) - 1))

    pass_histories = []
    for _ in range(bf_count):
        pass_r = []
        while not fb.obs.finished():
            fb.obs.step()
            vals = [float(v.magnitude) for v in fb.obs.state][:3]  # [X, S, r]

            if any(not np.isfinite(v) for v in vals):
                raise RuntimeError("state collapsed: non-finite state (NaN/Inf)")
            if not np.all(np.isfinite(fb.obs.P)):
                raise RuntimeError("state collapsed: non-finite covariance (NaN/Inf)")
            if vals[0] < 1e-12 or vals[1] < 1e-12:
                raise RuntimeError(
                    f"state collapsed: X or S below floor (X={vals[0]:.3e}, S={vals[1]:.3e})"
                )

            pass_r.append(vals[2])
        pass_histories.append(np.array(pass_r))
        fb.finishing_steps()
        if reset_covariance:
            fb.obs.P = P0.copy()

    # BUG FIX: previously returned np.concatenate(pass_histories) -- all
    # bf_count passes joined together -- which let convergence_step() count
    # a transient dip near truth during an EARLY pass as "converged," even
    # if the estimate drifted back away by the time the actual FINAL pass
    # ended. Production resets to the original guess at the start of every
    # pass, so an early pass touching truth briefly says nothing about the
    # algorithm's actual final answer. Only the final pass's history is now
    # used for convergence checking -- "did it end up near truth," not "did
    # it ever touch truth at any point."
    final_pass_r_history = pass_histories[-1]
    final_r = pass_histories[-1][-1]
    return final_pass_r_history, final_r


def convergence_step(r_history, true_r, threshold=CONVERGENCE_THRESHOLD,
                      min_consecutive=CONSECUTIVE_STEPS_REQUIRED):
    """Returns the step index where a sustained-TO-THE-END convergence window
    begins, or None.

    BUG FIX (round 2): the earlier version scanned for the FIRST sustained
    window anywhere in the final pass -- but that window could occur in the
    MIDDLE of the pass, with the estimate then drifting away again before
    the pass actually ends. That let runs get labeled "converged" while
    ending up far from truth (exactly what the previous checkpoint run
    showed: n_converged=3/3 alongside relerr_mean~0.29). "Converged" must
    mean the run's ACTUAL FINAL answer is trustworthy -- so this now checks
    only the TRAILING min_consecutive steps (i.e., does the run END
    converged), not whether it passed near truth transiently at some earlier
    point. Plausibly connects to the paper's own point that r's
    identifiability is time-varying across the trajectory, not uniform --
    the estimate can pass through a well-identified window mid-pass and
    drift again near a poorly-identified boundary.
    """
    if len(r_history) < min_consecutive:
        return None
    tail = r_history[-min_consecutive:]
    rel_err_tail = np.abs(tail - true_r) / abs(true_r)
    if np.all(rel_err_tail < threshold):
        return len(r_history) - min_consecutive
    return None


def classify_outcome(failure_reason, conv_step, final_relerr):
    """Priority-ordered, mutually-exclusive classification:
    1. failure_reason is not None (includes state-collapse aborts) -> diverged
    2. sustained convergence achieved                                -> converged
    3. final relative error >= DIVERGENCE_THRESHOLD                   -> diverged
    4. otherwise                                                       -> inconclusive
    """
    if failure_reason is not None:
        return "diverged"
    if conv_step is not None:
        return "converged"
    if final_relerr >= DIVERGENCE_THRESHOLD:
        return "diverged"
    return "inconclusive"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--reset-covariance", action="store_true",
                        help="restore P0 before every pass (default: P carries over)")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Timestamped output directory -- data AND plots for this run both
    # land here, bundled together.
    # ------------------------------------------------------------------
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path("grid_e_vs_c_results") / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_out = output_dir / f"{timestamp}_raw.csv"
    summary_out = output_dir / f"{timestamp}_summary.csv"
    cstar_out = output_dir / f"{timestamp}_cstar.csv"

    (simulation_mode, base_duration, rate_constant, s0, x0, ks,
     true_r, true_x0, true_s0, unit_x0, unit_s0, unit_r) = build_ground_truth()

    # BUG FIX: config.yaml's kalman_filter.R_scale=0.01 was left over from
    # the earlier, much-larger-magnitude system (X0~25-200) and is being
    # used with the DEFAULT (additive-Gaussian, raw-X) observation mode --
    # two compounding problems at these tiny magnitudes (X0=0.05):
    #   1. SCALE: sqrt(0.01)=0.1 as an absolute measurement-noise std is
    #      literally 2x the size of X0 itself -- every measurement would
    #      look like almost pure noise to the filter, regardless of P0.
    #   2. MODEL TYPE: the data is actually generated with MULTIPLICATIVE
    #      LOGNORMAL noise (noise_configuration.noise_type), not additive
    #      Gaussian -- the same mismatch already found and fixed for the
    #      discrete Bayes filter earlier. Comparing raw X under an additive
    #      assumption is simply the wrong likelihood for this data.
    # Fix: enable kalman_filter.py's ALREADY-BUILT log_observation mode
    # (compares log(X) instead of raw X -- exactly matches lognormal noise)
    # and derive R from the actual noise sigma, not a stale config value.
    lognormal_sigma = float(config["noise_configuration"].get("lognormal_sigma", 0.02))
    R_scale = lognormal_sigma ** 2
    logger.info(f"Using log_observation=True with R_scale={R_scale:g} "
                f"(= lognormal_sigma^2, sigma={lognormal_sigma:g}) -- NOT "
                f"config.yaml's kalman_filter.R_scale={config['kalman_filter']['R_scale']:g}, "
                f"which was scaled for a different system entirely.\n")
    bf_count = config["back_and_forth"]["back_and_forth_count"]
    logger.info(f"back_and_forth_count={bf_count}, Q_scales={Q_SCALES} (fixed), "
                f"R_scale={R_scale:g} (fixed, from actual data noise level), "
                f"reset_covariance={args.reset_covariance}\n")

    if args.full:
        e_levels = E_LEVELS_FULL
        c_scales = C_SCALES_FULL
        n_realizations = N_REALIZATIONS_FULL
    else:
        e_levels = E_LEVELS_CHECKPOINT
        c_scales = C_SCALES_CHECKPOINT
        n_realizations = N_REALIZATIONS_CHECKPOINT
        logger.info(f"CHECKPOINT MODE: e={e_levels}, c={c_scales}, "
                    f"{n_realizations} realizations.\n")

    rows = []
    for real_idx in range(n_realizations):
        seed = BASE_SEED + real_idx
        exp_time, exp_s, exp_x, sys = generate_trajectory(
            base_duration, rate_constant, s0, x0, ks, simulation_mode, seed
        )
        n_points = len(exp_time)
        time_mag = np.array([float(t.magnitude) for t in exp_time])
        X_obs = np.array([float(v.magnitude) for v in exp_x])
        ts = TimeSeries(time=exp_time, output=exp_x)

        logger.info(f"realization {real_idx} ({n_points} pts, seed={seed})")

        for e in e_levels:
            guess_state, guess_mags = build_guess_state(
                true_x0, true_s0, true_r, e, unit_x0, unit_s0, unit_r
            )

            ols_r, ols_success = ols_growth_curve_fair(time_mag, X_obs, *guess_mags)
            ols_err = abs(ols_r - true_r) / true_r

            for q_scale in Q_SCALES:  # single value for now -- see Q_SCALES comment
                Q = build_scaled_covariance(guess_mags, q_scale)

                for c in c_scales:
                    P0 = build_scaled_covariance(guess_mags, c)

                    try:
                        r_history, final_r = run_ekf_full(
                            sys, ts, guess_state, P0, Q, R_scale, bf_count,
                            reset_covariance=args.reset_covariance,
                        )
                        final_err = abs(final_r - true_r) / true_r
                        conv_step = convergence_step(r_history, true_r)
                        failure_reason = None
                    except Exception as exc:
                        final_r = np.nan
                        final_err = np.nan
                        conv_step = None
                        failure_reason = str(exc)
                        logger.warning(f"  combo={_combo_label(e)} q={q_scale:g} c={c:g} "
                                       f"realization={real_idx} FAILED: {failure_reason}")

                    outcome = classify_outcome(
                        failure_reason, conv_step,
                        final_err if not np.isnan(final_err) else np.inf,
                    )

                    rows.append(dict(
                        e=e, combo=_combo_label(e), q=q_scale, c=c,
                        realization=real_idx, seed=seed,
                        ekf_final_r=final_r, ekf_relerr_r=final_err,
                        outcome=outcome, ekf_convergence_step=conv_step,
                        failure_reason=failure_reason,
                        ols_r=ols_r, ols_relerr_r=ols_err, ols_success=ols_success,
                    ))

    df = pd.DataFrame(rows)
    df.to_csv(raw_out, index=False)
    logger.info(f"\nSaved {len(df)} raw rows to {raw_out}")

    def _rmse(values):
        valid = values.dropna()
        if len(valid) == 0:
            return np.nan
        return float(np.sqrt(np.mean((valid - true_r) ** 2)))

    summary_rows = []
    for (combo, q, c), group in df.groupby(["combo", "q", "c"]):
        rmse = _rmse(group["ekf_final_r"])
        ols_rmse = _rmse(group["ols_r"])
        n = len(group)
        n_converged = (group["outcome"] == "converged").sum()
        n_diverged = (group["outcome"] == "diverged").sum()
        n_inconclusive = (group["outcome"] == "inconclusive").sum()
        n_collapsed = group["failure_reason"].apply(
            lambda s: isinstance(s, str) and "collapsed" in s
        ).sum()
        n_large_error_no_collapse = (
            (group["outcome"] == "diverged") & (group["failure_reason"].isna())
        ).sum()

        # Per feedback #8 (the biggest scientific concern raised): a P0 that
        # collapses 90% of the time but produces one perfect survivor would
        # otherwise look like the "best" P0 by RMSE alone, since dropna()
        # silently excludes the failures. success_rate makes that visible
        # and is used to GATE which cells are eligible for c* below.
        success_rate = float((n - n_collapsed) / n) if n > 0 else np.nan
        collapse_rate = float(n_collapsed / n) if n > 0 else np.nan
        prob_converged = float(n_converged / n) if n > 0 else np.nan

        # Per feedback #14/15: distributional statistics on RELATIVE error
        # (not just RMSE on raw r). CI uses Student-t (not normal/1.96),
        # per feedback #4 -- more correct for small-to-moderate n; converges
        # to the normal approximation as n grows anyway, so this is strictly
        # more correct with no real downside.
        relerr_valid = group["ekf_relerr_r"].dropna()
        if len(relerr_valid) > 0:
            relerr_mean = float(relerr_valid.mean())
            relerr_median = float(relerr_valid.median())
            relerr_std = float(relerr_valid.std()) if len(relerr_valid) > 1 else 0.0
            relerr_p95 = float(relerr_valid.quantile(0.95))
            n_valid = len(relerr_valid)
            if n_valid > 1:
                sem = relerr_std / np.sqrt(n_valid)
                t_crit = stats.t.ppf(0.975, df=n_valid - 1)
                ci_lower = relerr_mean - t_crit * sem
                ci_upper = relerr_mean + t_crit * sem
            else:
                ci_lower = ci_upper = np.nan
        else:
            relerr_mean = relerr_median = relerr_std = relerr_p95 = np.nan
            ci_lower = ci_upper = np.nan

        summary_rows.append(dict(
            combo=combo, e=group["e"].iloc[0], q=q, c=c, n=n,
            RMSE=rmse, ols_RMSE=ols_rmse,
            n_converged=n_converged, n_diverged=n_diverged, n_inconclusive=n_inconclusive,
            n_collapsed=n_collapsed, n_large_error_no_collapse=n_large_error_no_collapse,
            success_rate=success_rate, collapse_rate=collapse_rate,
            prob_converged=prob_converged,
            relerr_mean=relerr_mean, relerr_median=relerr_median, relerr_std=relerr_std,
            relerr_p95=relerr_p95, relerr_ci95_lower=ci_lower, relerr_ci95_upper=ci_upper,
            ols_relerr_mean=group["ols_relerr_r"].mean(),
        ))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(summary_out, index=False)
    logger.info(f"Saved summary to {summary_out}")

    # c*(combo), q*(combo) = argmin_{q,c} RMSE, GATED by success_rate >= 0.9
    # (per feedback #8 -- otherwise an unstable P0 with one lucky survivor
    # can look like the "best" P0 purely because dropna() hides how often
    # it failed). Groups by combo alone -- with Q_SCALES=[1e-4] today, q_star
    # is trivially the only value, but this is already correct for the
    # reviewer's recommended follow-up 2D (P0,Q) sweep once Q_SCALES grows.
    SUCCESS_RATE_THRESHOLD = 0.90
    cstar_rows = []
    for combo, group in summary.groupby("combo"):
        eligible = group[group["success_rate"] >= SUCCESS_RATE_THRESHOLD].dropna(subset=["RMSE"])
        if len(eligible) == 0:
            cstar_rows.append(dict(
                combo=combo, c_star=None, q_star=None, rmse_at_cstar=None,
                note=f"no (q,c) met the {SUCCESS_RATE_THRESHOLD:.0%} success-rate threshold"
            ))
            continue
        best = eligible.loc[eligible["RMSE"].idxmin()]
        cstar_rows.append(dict(combo=combo, c_star=best["c"], q_star=best["q"],
                                rmse_at_cstar=best["RMSE"],
                                success_rate_at_cstar=best["success_rate"],
                                n_converged_at_cstar=best["n_converged"],
                                n_diverged_at_cstar=best["n_diverged"], note=None))
    cstar_df = pd.DataFrame(cstar_rows)
    cstar_df.to_csv(cstar_out, index=False)
    logger.info(f"Saved c*(combo) to {cstar_out}")

    settings = {
        "E_LEVELS_FULL": E_LEVELS_FULL,
        "E_LEVELS_CHECKPOINT": E_LEVELS_CHECKPOINT,
        "C_SCALES_FULL": C_SCALES_FULL,
        "C_SCALES_CHECKPOINT": C_SCALES_CHECKPOINT,
        "CONVERGENCE_THRESHOLD": CONVERGENCE_THRESHOLD,
        "CONSECUTIVE_STEPS_REQUIRED": CONSECUTIVE_STEPS_REQUIRED,
        "DIVERGENCE_THRESHOLD": DIVERGENCE_THRESHOLD,
        "BASE_SEED": BASE_SEED,
        "N_REALIZATIONS_FULL": N_REALIZATIONS_FULL,
        "N_REALIZATIONS_CHECKPOINT": N_REALIZATIONS_CHECKPOINT,
        "Q_SCALES": Q_SCALES,
        "BACK_AND_FORTH_COUNT": bf_count,
        "full_run": args.full,
        "RESET_COVARIANCE": args.reset_covariance,
        "LOGNORMAL_SIGMA": lognormal_sigma,
        "R_SCALE": R_scale,
    }
    with open(output_dir / f"{timestamp}_settings.json", "w") as f:
        json.dump(settings, f, indent=4)

    print("\n--- SUMMARY ---")
    print(summary.to_string(index=False))
    print("\n--- c*(combo): optimal P0 scale per guess-error combo ---")
    print(cstar_df.to_string(index=False))

    # ------------------------------------------------------------------
    # Plots -- all 5 saved into the SAME timestamped folder as the data.
    # ------------------------------------------------------------------
    logger.info(f"\nGenerating plots into {output_dir} ...")
    plot_heatmap(summary, "combo", "RMSE", "RMSE(r) heatmap", "viridis_r",
                 output_dir / "heatmap_rmse.png")
    plot_heatmap(summary, "combo", "n_converged", "Converged count (out of n) heatmap",
                 "Greens", output_dir / "heatmap_converged.png", fmt="{:.0f}")
    plot_heatmap(summary, "combo", "n_diverged", "Diverged count (out of n) heatmap",
                 "Reds", output_dir / "heatmap_diverged.png", fmt="{:.0f}")
    plot_rmse_vs_c(summary, "combo", output_dir / "lineplot_rmse_vs_c.png")
    plot_ols_vs_ekf(summary, "combo", output_dir / "lineplot_ols_vs_ekf.png")
    logger.info(f"Done. All data + 5 plots in {output_dir}")


if __name__ == "__main__":
    main()
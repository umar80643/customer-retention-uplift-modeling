"""
bootstrap_validation.py
------------------------
Everything reported so far (Qini AUUC lift, business net-value gaps) came
from ONE train/test split. That's not good enough to claim "S-learner
beats X-learner" or "uplift targeting beats naive risk targeting" --
those could just be noise from how the 30% test fold happened to split.

This script re-fits nothing; it re-EVALUATES via bootstrap resampling of
the held-out test set (2,000 resamples with replacement), which is the
standard way to turn a single point estimate into a confidence interval
without needing to retrain models hundreds of times.

Two things get bootstrapped:
  1. Qini AUUC lift for each learner -- is S-learner's edge over
     X-learner/T-learner real, or within noise?
  2. Business net-value gap (uplift targeting vs. naive risk targeting)
     at the 30% budget -- is the $16,546 gap real, or could it be $0
     (or negative) on a different sample?
"""

import sys
sys.path.insert(0, "/home/claude/uplift_project/src")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from uplift_models import (
    run_pipeline, prep_features, fit_s_learner, fit_t_learner, fit_x_learner,
    qini_curve, FEATURE_COLS,
)
from business_impact import segment_customers, simulate_policy, OFFER_COST

N_BOOTSTRAP = 2000
RNG_SEED = 123


def bootstrap_qini_lift(uplift_scores, treatment, outcome, n_boot=N_BOOTSTRAP, seed=RNG_SEED):
    """Bootstrap the Qini AUUC lift-over-random for one model's predictions."""
    rng = np.random.default_rng(seed)
    n = len(uplift_scores)
    lifts = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        frac, qini, auuc_model, auuc_random = qini_curve(
            uplift_scores[idx], treatment[idx], outcome[idx]
        )
        lifts[b] = auuc_model - auuc_random
    return lifts


def bootstrap_business_gap(df_test, uplift_scores, p0, budget_fraction=0.30, n_boot=N_BOOTSTRAP, seed=RNG_SEED):
    """
    Bootstrap the net-value GAP between uplift-based and naive risk-based
    targeting, at a fixed budget, using expected-value policy evaluation
    (see business_impact.simulate_policy) on each resample.
    """
    rng = np.random.default_rng(seed)
    n = len(df_test)
    n_budget = int(n * budget_fraction)
    gaps = np.empty(n_boot)

    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        df_b = df_test.iloc[idx].reset_index(drop=True)
        uplift_b = uplift_scores[idx]
        p0_b = p0[idx]

        risk_order = np.argsort(-p0_b)
        risk_mask = np.zeros(n, dtype=bool)
        risk_mask[risk_order[:n_budget]] = True

        uplift_order = np.argsort(-uplift_b)
        uplift_mask = np.zeros(n, dtype=bool)
        uplift_mask[uplift_order[:n_budget]] = True

        naive_val = simulate_policy(df_b, risk_mask)["net_value"]
        uplift_val = simulate_policy(df_b, uplift_mask)["net_value"]
        gaps[b] = uplift_val - naive_val

    return gaps


def summarize(arr, label):
    lo, hi = np.percentile(arr, [2.5, 97.5])
    mean = arr.mean()
    frac_positive = (arr > 0).mean()
    print(f"{label:45s} mean={mean:10,.1f}  95% CI=[{lo:10,.1f}, {hi:10,.1f}]  P(>0)={frac_positive:.3f}")
    return mean, lo, hi, frac_positive


if __name__ == "__main__":
    data_path = "/home/claude/uplift_project/data/telco_retention_rct.csv"
    df, X_test, idx_test, t_test, y_test_churn, results = run_pipeline(data_path)
    y_test_retained = (1 - y_test_churn).values
    t_test_arr = t_test.values

    print("\n=== Bootstrap: Qini AUUC lift over random (95%% CI, n=%d resamples) ===" % N_BOOTSTRAP)
    boot_results = {}
    for name, r in results.items():
        lifts = bootstrap_qini_lift(r["uplift_scores"], t_test_arr, y_test_retained)
        boot_results[name] = lifts
        summarize(lifts, name)

    print("\n=== Is S-learner's edge over X-learner real? (paired bootstrap difference) ===")
    diff = boot_results["S-learner (naive baseline)"] - boot_results["X-learner (EconML)"]
    summarize(diff, "S-learner minus X-learner (Qini lift)")

    print("\n=== Bootstrap: business net-value gap, uplift-targeting vs naive-risk-targeting @ 30% budget ===")
    X = prep_features(df)
    t = df["treatment"]; y = df["churn"]
    idx = np.arange(len(df))
    idx_train, idx_test2 = train_test_split(idx, test_size=0.30, random_state=7, stratify=t)
    predict_fn = fit_s_learner(X.iloc[idx_train], t.iloc[idx_train], y.iloc[idx_train])
    uplift_test, p0, p1 = predict_fn(X.iloc[idx_test2])
    df_test = df.iloc[idx_test2].reset_index(drop=True)

    gaps = bootstrap_business_gap(df_test, uplift_test, p0, budget_fraction=0.30)
    summarize(gaps, "Uplift minus naive-risk net value ($)")

    np.save("/home/claude/uplift_project/outputs/_bootstrap_qini_lifts.npy", boot_results, allow_pickle=True)
    np.save("/home/claude/uplift_project/outputs/_bootstrap_business_gaps.npy", gaps)
    print("\nSaved bootstrap arrays for chart generation.")

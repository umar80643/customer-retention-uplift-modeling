"""
sensitivity_analysis.py
------------------------
Every finding in this project so far comes from ONE synthetic population
(heterogeneity="broad_smooth"). That's a real limitation: a reviewer
should ask "would S-learner still tie X-learner, and would the uplift-
targeting advantage still peak near the Persuadable segment size, on a
population with a DIFFERENT effect structure?"

This script re-runs the full pipeline (generate data -> fit S/T/X-learner
-> Qini eval -> business-impact budget sweep) across three structurally
different populations:

  1. broad_smooth  -- the original dataset. Effect varies gradually
                       across ~40% of customers.
  2. sparse_sharp   -- effect concentrated in a narrow ~12-13% subgroup,
                        with a LARGER effect size within it. This is the
                        textbook regime where S-learner's regularization
                        is expected to underperform T-/X-learner, because
                        a rare sharp signal gets shrunk toward zero by a
                        single pooled model.
  3. small_noisy    -- same broad structure as (1) but with a smaller
                        average effect and much higher individual-level
                        noise (harder signal-to-noise regime).

For each scenario we report: the S/T/X Qini ranking, whether uplift
targeting still beats naive risk targeting, and where the budget-sweep
advantage peaks relative to the TRUE persuadable segment size.
"""

import sys
sys.path.insert(0, "/home/claude/uplift_project/src")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from generate_data import generate_telco_uplift_data
from uplift_models import prep_features, fit_s_learner, fit_t_learner, fit_x_learner, qini_curve
from business_impact import segment_customers, run_business_comparison

SCENARIOS = ["broad_smooth", "sparse_sharp", "small_noisy"]
N_CUSTOMERS = 40_000
DATA_SEED = 42
SPLIT_SEED = 7


def run_scenario(heterogeneity: str):
    df = generate_telco_uplift_data(n_customers=N_CUSTOMERS, seed=DATA_SEED, heterogeneity=heterogeneity)
    true_persuadable_frac = (df["_true_ite"] < -0.02).mean()

    X = prep_features(df)
    t = df["treatment"]
    y = df["churn"]
    idx = np.arange(len(df))
    idx_train, idx_test = train_test_split(idx, test_size=0.30, random_state=SPLIT_SEED, stratify=t)
    X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
    t_train, t_test = t.iloc[idx_train], t.iloc[idx_test]
    y_train = y.iloc[idx_train]
    y_test_retained = (1 - y.iloc[idx_test]).values

    learners = {"S-learner": fit_s_learner, "T-learner": fit_t_learner, "X-learner": fit_x_learner}
    qini_lifts = {}
    for name, fit_fn in learners.items():
        predict_fn = fit_fn(X_train, t_train, y_train)
        uplift_scores, p0, p1 = predict_fn(X_test)
        frac, qini, auuc_model, auuc_random = qini_curve(uplift_scores, t_test.values, y_test_retained)
        qini_lifts[name] = auuc_model - auuc_random
        if name == "S-learner":
            s_uplift, s_p0, s_p1 = uplift_scores, p0, p1

    # Business-impact budget sweep using the S-learner (kept consistent
    # with the main report's choice of production model)
    budgets = np.arange(0.05, 0.85, 0.05)
    gaps_vs_naive = []
    for b in budgets:
        r, _, _ = run_business_comparison(df, X, idx_test, s_uplift, s_p0, s_p1, budget_fraction=b)
        gaps_vs_naive.append(r["Uplift-based targeting"]["net_value"] - r["Naive risk-based targeting"]["net_value"])
    peak_budget = budgets[int(np.argmax(gaps_vs_naive))]
    max_gap = max(gaps_vs_naive)
    gap_always_nonneg = all(g >= -1e-6 for g in gaps_vs_naive)

    return {
        "scenario": heterogeneity,
        "true_persuadable_frac": true_persuadable_frac,
        "qini_lifts": qini_lifts,
        "ranking": sorted(qini_lifts, key=qini_lifts.get, reverse=True),
        "peak_budget": peak_budget,
        "max_gap_vs_naive": max_gap,
        "gap_always_nonneg": gap_always_nonneg,
        "budgets": budgets,
        "gaps_vs_naive": gaps_vs_naive,
    }


if __name__ == "__main__":
    all_results = []
    for scenario in SCENARIOS:
        print(f"\n{'='*70}\nSCENARIO: {scenario}\n{'='*70}")
        r = run_scenario(scenario)
        all_results.append(r)
        print(f"True persuadable fraction: {r['true_persuadable_frac']:.1%}")
        print("Qini AUUC lift over random:")
        for name, lift in r["qini_lifts"].items():
            print(f"  {name:12s}: {lift:8.2f}")
        print(f"Ranking (best to worst): {' > '.join(r['ranking'])}")
        print(f"Budget-sweep peak advantage: {r['max_gap_vs_naive']:,.0f} at budget={r['peak_budget']:.0%}")
        print(f"Uplift targeting >= naive risk targeting at EVERY budget tested: {r['gap_always_nonneg']}")

    print(f"\n{'='*70}\nCROSS-SCENARIO SUMMARY\n{'='*70}")
    summary_rows = []
    for r in all_results:
        summary_rows.append({
            "scenario": r["scenario"],
            "true_persuadable_%": f"{r['true_persuadable_frac']:.1%}",
            "qini_ranking": " > ".join(r["ranking"]),
            "peak_budget_%": f"{r['peak_budget']:.0%}",
            "uplift_always_>=_naive": r["gap_always_nonneg"],
        })
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))
    summary_df.to_csv("/home/claude/uplift_project/outputs/_sensitivity_summary.csv", index=False)

    # Save full sweep data for chart generation
    import pickle
    with open("/home/claude/uplift_project/outputs/_sensitivity_full.pkl", "wb") as f:
        pickle.dump(all_results, f)
    print("\nSaved sensitivity summary + full results.")

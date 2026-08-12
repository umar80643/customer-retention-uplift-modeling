"""
business_impact.py
-------------------
Two things a churn CLASSIFIER can't give you, but an UPLIFT model can:

  1. A segmentation of customers into the four uplift archetypes
     (Persuadables / Sure Things / Lost Causes / Sleeping Dogs), using
     BOTH the predicted P(churn|control) and P(churn|treated) -- not
     just risk.

  2. A dollar-denominated comparison of targeting strategies:
       (a) Naive risk-based targeting: offer the discount to everyone
           ABOVE a churn-risk threshold (what most churn-prediction
           projects implicitly recommend).
       (b) Uplift-based targeting: offer the discount only to customers
           with the highest predicted uplift (Persuadables), regardless
           of their raw risk level.
     We simulate realized outcomes under each policy using the KNOWN
     ground-truth potential outcomes (only possible because this is
     synthetic data -- this is exactly the "policy evaluation" problem
     that makes uplift modeling valuable and hard in the real world).
"""

import numpy as np
import pandas as pd

OFFER_COST = 15.0


def segment_customers(p0, p1):
    """
    p0 = predicted P(churn | control), p1 = predicted P(churn | treated)
    Returns archetype labels using median splits on risk and on uplift,
    matching the standard 4-quadrant uplift framework.
    """
    uplift = p0 - p1  # positive = offer helps
    risk_median = np.median(p0)
    uplift_median = np.median(uplift)

    labels = np.empty(len(p0), dtype=object)
    high_risk = p0 >= risk_median
    helps = uplift >= uplift_median

    labels[high_risk & helps] = "Persuadable"
    labels[~high_risk & helps] = "Sure Thing (would stay anyway, offer still 'helps' slightly)"
    labels[high_risk & ~helps] = "Lost Cause"
    labels[~high_risk & ~helps] = "Sleeping Dog risk zone"
    return labels, uplift


def simulate_policy(df_test, treat_mask):
    """
    Given a boolean mask of who GETS the offer under a policy, compute
    EXPECTED outcomes using the ground-truth potential-outcome
    probabilities for each customer (only possible with synthetic data
    -- this is the oracle evaluation a real company can't do without an
    actual large-scale A/B test).

    We deliberately use EXPECTED values (not a single stochastic
    Bernoulli draw) because with ~12k test customers and a ~20% churn
    rate, one random draw per policy introduces sampling noise on the
    order of the effect size itself, which would make the three
    policies look artificially similar or even flip their ranking.
    Expected value isolates the actual policy quality.
    """
    p_churn = np.where(
        treat_mask,
        df_test["_true_p_churn_treated"].values,
        df_test["_true_p_churn_control"].values,
    )
    cost = np.where(treat_mask, OFFER_COST, 0.0)
    clv = df_test["clv_if_retained"].values

    expected_retained = (1 - p_churn)
    expected_revenue_saved = (expected_retained * clv).sum()
    net_value = expected_revenue_saved - cost.sum()
    return {
        "n_targeted": int(treat_mask.sum()),
        "total_offer_cost": float(cost.sum()),
        "expected_churn_rate": float(p_churn.mean()),
        "expected_customers_retained": float(expected_retained.sum()),
        "expected_revenue_saved": float(expected_revenue_saved),
        "net_value": float(net_value),
    }


def run_business_comparison(df, X_test, idx_test, uplift_scores, p0, p1, budget_fraction=0.30, seed=99):
    """
    Compares three targeting policies at the SAME budget (same number of
    customers offered the discount, i.e. an apples-to-apples comparison
    of WHO you'd pick with a fixed retention budget):

      1. Random targeting            -- baseline / no model at all.
      2. Naive risk-based targeting  -- offer to the highest-churn-risk
                                         customers (what a plain churn
                                         classifier would recommend).
      3. Uplift-based targeting      -- offer to the highest-predicted-
                                         uplift customers (Persuadables).
    """
    rng = np.random.default_rng(seed)
    df_test = df.iloc[idx_test].reset_index(drop=True)
    n = len(df_test)
    n_budget = int(n * budget_fraction)

    # Policy 1: random
    random_mask = np.zeros(n, dtype=bool)
    random_mask[rng.choice(n, n_budget, replace=False)] = True

    # Policy 2: naive risk-based (target highest predicted P(churn|control))
    risk_order = np.argsort(-p0)
    risk_mask = np.zeros(n, dtype=bool)
    risk_mask[risk_order[:n_budget]] = True

    # Policy 3: uplift-based (target highest predicted uplift)
    uplift_order = np.argsort(-uplift_scores)
    uplift_mask = np.zeros(n, dtype=bool)
    uplift_mask[uplift_order[:n_budget]] = True

    results = {
        "Random targeting": simulate_policy(df_test, random_mask),
        "Naive risk-based targeting": simulate_policy(df_test, risk_mask),
        "Uplift-based targeting": simulate_policy(df_test, uplift_mask),
    }
    return results, budget_fraction, n_budget


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/home/claude/uplift_project/src")
    from uplift_models import run_pipeline

    data_path = "/home/claude/uplift_project/data/telco_retention_rct.csv"
    df, X_test, idx_test, t_test, y_test_churn, results = run_pipeline(data_path)

    # Use the S-learner (this dataset's actual winner -- see uplift_models.py output)
    from uplift_models import prep_features, fit_s_learner
    X = prep_features(df)
    t = df["treatment"]
    y = df["churn"]
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(df))
    idx_train, idx_test2 = train_test_split(idx, test_size=0.30, random_state=7, stratify=t)
    predict_fn = fit_s_learner(X.iloc[idx_train], t.iloc[idx_train], y.iloc[idx_train])
    uplift_test, p0, p1 = predict_fn(X.iloc[idx_test2])

    labels, uplift = segment_customers(p0, p1)
    print("\nSegment sizes (S-learner, held-out test set):")
    print(pd.Series(labels).value_counts())

    biz_results, frac, n_budget = run_business_comparison(df, X, idx_test2, uplift_test, p0, p1)
    print(f"\nBusiness impact @ fixed budget = top {frac:.0%} of test set ({n_budget:,} customers offered discount)")
    for policy, r in biz_results.items():
        print(f"\n{policy}:")
        for k, v in r.items():
            print(f"  {k}: {v:,.2f}" if isinstance(v, float) else f"  {k}: {v:,}")

"""
uplift_models.py
-----------------
Builds and compares three approaches to targeting a retention offer:

  1. S-learner (naive)  -- one model, treatment as a feature.
                            This is what most "churn prediction" projects
                            stop at. It systematically underestimates
                            heterogeneity because a single tree/GBM will
                            rarely split hard enough on the treatment
                            feature alone.
  2. T-learner           -- two separate models, one trained on treated
                            customers only, one on control only.
                            uplift(x) = P(churn | control, x) - P(churn | treated, x)
  3. X-learner (EconML)  -- imputes individual treatment effects using
                            cross-arm models, then smooths with a
                            propensity-weighted second stage. Generally
                            the strongest of the three when treatment
                            groups are imbalanced or effects are sparse.

All three are evaluated two ways:
  a) Against GROUND TRUTH ITE (only possible because our data is
     synthetic) -- Spearman correlation + calibration plot.
  b) Via the QINI CURVE on held-out data using ONLY observed outcomes,
     which is the metric you'd actually use on real campaign data where
     ground truth ITE is unobservable.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder
from scipy.stats import spearmanr

FEATURE_COLS = [
    "tenure_months", "monthly_charge", "num_support_calls",
    "contract_type", "has_autopay", "satisfaction_score",
    "data_usage_gb", "competitor_offer_seen",
    "price_sensitivity", "brand_attachment",
]


def prep_features(df: pd.DataFrame):
    X = pd.get_dummies(df[FEATURE_COLS], columns=["contract_type"], drop_first=True)
    return X


def fit_s_learner(X_train, t_train, y_train):
    """Single model, treatment as a feature. Predict under both arms."""
    Xt = X_train.copy()
    Xt["treatment"] = t_train
    model = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0)
    model.fit(Xt, y_train)

    def predict_uplift(X):
        X1 = X.copy(); X1["treatment"] = 1
        X0 = X.copy(); X0["treatment"] = 0
        p1 = model.predict_proba(X1)[:, 1]
        p0 = model.predict_proba(X0)[:, 1]
        return p0 - p1, p0, p1  # uplift = churn reduction (positive = good)

    return predict_uplift


def fit_t_learner(X_train, t_train, y_train):
    """Two independent models, one per arm."""
    model_treated = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=1)
    model_control = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=2)
    model_treated.fit(X_train[t_train == 1], y_train[t_train == 1])
    model_control.fit(X_train[t_train == 0], y_train[t_train == 0])

    def predict_uplift(X):
        p1 = model_treated.predict_proba(X)[:, 1]
        p0 = model_control.predict_proba(X)[:, 1]
        return p0 - p1, p0, p1

    return predict_uplift


def fit_x_learner(X_train, t_train, y_train):
    """EconML X-learner with GBM base learners + logistic propensity model."""
    from econml.metalearners import XLearner
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import GradientBoostingRegressor

    # Stage 1 (outcome models): Y is binary churn -> classifiers, correct.
    models = [GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=i) for i in range(2)]
    # Stage 2 (CATE-imputation models): these predict a CONTINUOUS
    # pseudo-effect (imputed treatment effect), not a class label.
    # Using classifiers here was a bug -- sklearn's .predict() on a
    # classifier returns discrete labels {0,1}, collapsing the whole
    # uplift distribution to {-1, 0, 1}. Must be regressors.
    cate_models = [GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=i + 10) for i in range(2)]
    prop_model = LogisticRegression(max_iter=1000)

    xl = XLearner(models=models, cate_models=cate_models, propensity_model=prop_model)
    xl.fit(Y=y_train.values, T=t_train.values, X=X_train.values)

    def predict_uplift(X):
        # econml effect() returns E[Y(1)-Y(0)]; our Y=churn so positive
        # effect() = MORE churn under treatment. We want "risk reduction"
        # convention (positive = good) to match the other two learners,
        # so we flip the sign.
        cate = xl.effect(X.values)
        uplift = -cate
        return uplift, None, None

    return predict_uplift


def qini_curve(uplift_scores, treatment, outcome):
    """
    Standard Qini curve computed from OBSERVED outcomes only (no ground
    truth needed -- this is the real-world-usable evaluation metric).
    outcome here should be coded so 1 = GOOD event (e.g. retained=1).
    Returns (fractions, qini_values, auuc_uplift_model, auuc_random).
    """
    order = np.argsort(-uplift_scores)
    t = treatment[order]
    y = outcome[order]
    n = len(y)

    n_t_cum = np.cumsum(t)
    n_c_cum = np.cumsum(1 - t)
    y_t_cum = np.cumsum(y * t)
    y_c_cum = np.cumsum(y * (1 - t))

    # avoid div by zero on the first few rows
    n_t_cum_safe = np.where(n_t_cum == 0, 1, n_t_cum)
    n_c_cum_safe = np.where(n_c_cum == 0, 1, n_c_cum)

    qini = y_t_cum - y_c_cum * (n_t_cum / n_c_cum_safe)
    qini = np.where(n_c_cum == 0, 0, qini)
    fractions = np.arange(1, n + 1) / n

    auuc_model = np.trapezoid(qini, fractions)
    # random targeting baseline: straight line from 0 to overall qini at n
    auuc_random = qini[-1] * 0.5
    return fractions, qini, auuc_model, auuc_random


def run_pipeline(data_path: str):
    df = pd.read_csv(data_path)
    X = prep_features(df)
    t = df["treatment"]
    y_churn = df["churn"]
    y_retained = 1 - y_churn  # "good outcome" convention for Qini

    idx = np.arange(len(df))
    idx_train, idx_test = train_test_split(idx, test_size=0.30, random_state=7, stratify=t)

    X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
    t_train = t.iloc[idx_train]
    t_test = t.iloc[idx_test]
    y_train = y_churn.iloc[idx_train]
    y_test_churn = y_churn.iloc[idx_test]
    y_test_retained = y_retained.iloc[idx_test]

    results = {}
    learners = {
        "S-learner (naive baseline)": fit_s_learner,
        "T-learner": fit_t_learner,
        "X-learner (EconML)": fit_x_learner,
    }

    for name, fit_fn in learners.items():
        predict_fn = fit_fn(X_train, t_train, y_train)
        uplift_test, p0, p1 = predict_fn(X_test)

        frac, qini, auuc_model, auuc_random = qini_curve(
            uplift_test, t_test.values, y_test_retained.values
        )
        true_ite_test = -df["_true_ite"].iloc[idx_test].values  # flip to "risk reduction" convention
        spearman_corr, _ = spearmanr(uplift_test, true_ite_test)

        results[name] = {
            "uplift_scores": uplift_test,
            "qini_fractions": frac,
            "qini_values": qini,
            "auuc_model": auuc_model,
            "auuc_random": auuc_random,
            "qini_improvement_over_random": auuc_model - auuc_random,
            "spearman_vs_ground_truth": spearman_corr,
        }
        print(f"{name:32s} | Qini AUUC={auuc_model:9.2f} "
              f"(random={auuc_random:9.2f}, lift={auuc_model - auuc_random:+8.2f}) "
              f"| Spearman vs true ITE={spearman_corr:.3f}")

    return df, X_test, idx_test, t_test, y_test_churn, results


if __name__ == "__main__":
    data_path = "/home/claude/uplift_project/data/telco_retention_rct.csv"
    run_pipeline(data_path)

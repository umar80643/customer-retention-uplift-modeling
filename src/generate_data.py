"""
generate_data.py
-----------------
Simulates a randomized controlled trial (RCT) for a telco retention campaign.

WHY SYNTHETIC DATA:
Real public RCT benchmarks for uplift modeling (e.g. the Hillstrom 2008
email-marketing dataset, MineThatData) are hosted on endpoints this
environment cannot reach. Rather than fake a "real" source, we build a
synthetic RCT with KNOWN ground-truth individual treatment effects (ITE).
This is standard practice in causal ML research (EconML / CausalML use the
same approach in their own validation suites) because it's the only way to
verify a model recovers the *correct* treatment effect per customer --
with real-world data you only ever observe one of the two potential
outcomes per person, so you can never check ground truth directly.

BUSINESS SETUP:
- 40,000 customers at risk of churn.
- Each customer is RANDOMLY assigned (p=0.5) to:
    treatment = 1 -> receives a retention offer (e.g. 20% discount call)
    treatment = 0 -> receives nothing (control)
- Outcome: churn (1 = customer churns within 30 days, 0 = retained)
- Every customer has a baseline churn probability AND a treatment effect
  that depends on their features (heterogeneous treatment effect / HTE).

FOUR CUSTOMER ARCHETYPES BAKED INTO THE SIMULATION:
  1. Persuadables    -- high baseline churn risk, offer meaningfully reduces it.
                        These are who a retention budget SHOULD go to.
  2. Sure Things     -- low baseline churn risk regardless of offer.
                        Wasted spend if targeted.
  3. Lost Causes     -- high baseline churn risk, offer doesn't help.
                        Wasted spend if targeted.
  4. Sleeping Dogs   -- offer *increases* churn (e.g. the discount call
                        reminds an otherwise-inattentive customer to
                        shop around / reminds them their bill is high).
                        Actively harmful to target.
"""

import numpy as np
import pandas as pd

RNG_SEED = 42


def generate_telco_uplift_data(
    n_customers: int = 40_000,
    seed: int = RNG_SEED,
    heterogeneity: str = "broad_smooth",
) -> pd.DataFrame:
    """
    heterogeneity controls the STRUCTURE of the treatment-effect
    heterogeneity, independent of everything else in the simulation.
    This exists so the whole modeling pipeline can be re-run on
    populations with genuinely different effect structures, to check
    which findings (e.g. "S-learner ~ X-learner > T-learner", "the
    uplift-targeting advantage peaks near the Persuadable segment size")
    are properties of the METHOD vs. artifacts of one dataset.

      "broad_smooth"   -- (default / original) persuadability is a smooth,
                           roughly-linear function of price_sensitivity.
                           ~40% of customers are meaningfully persuadable.
                           This is the easy case for an S-learner: effect
                           varies gradually, so a single regularized model
                           can represent it well.

      "sparse_sharp"   -- persuadability is concentrated in a NARROW,
                           threshold-defined subgroup (~12% of customers:
                           high price sensitivity AND month-to-month AND
                           low tenure) with a LARGER effect size within
                           that subgroup, and ~0 effect elsewhere. This is
                           the textbook case where S-learner is expected
                           to underperform: a single model's regularization
                           shrinks a rare, sharp signal toward zero, while
                           T-/X-learner can still isolate it because they
                           model each arm's outcome surface directly.

      "small_noisy"    -- the average treatment effect is much smaller
                           relative to individual-level noise (weak
                           signal-to-noise regime). Tests whether the
                           models' relative ranking and the business-value
                           conclusion still hold when the effect is harder
                           to detect at all -- a common real-world case
                           for mature, low-churn products.
    """
    rng = np.random.default_rng(seed)

    # ---------------------------------------------------------------
    # 1. Customer features (mix of continuous + categorical, realistic
    #    telco attributes a real CRM/billing system would actually have)
    # ---------------------------------------------------------------
    tenure_months = rng.gamma(shape=2.0, scale=14, size=n_customers).clip(1, 96)
    monthly_charge = rng.normal(70, 25, n_customers).clip(20, 150)
    num_support_calls = rng.poisson(1.2, n_customers)
    contract_type = rng.choice(
        ["month_to_month", "one_year", "two_year"],
        size=n_customers, p=[0.55, 0.25, 0.20]
    )
    has_autopay = rng.binomial(1, 0.45, n_customers)
    satisfaction_score = rng.normal(6.5, 2.0, n_customers).clip(0, 10)  # 0-10 NPS-style
    data_usage_gb = rng.gamma(shape=3.0, scale=8, size=n_customers).clip(0, 300)
    competitor_offer_seen = rng.binomial(1, 0.30, n_customers)  # proxy for "shopping around"

    contract_risk = pd.Series(contract_type).map(
        {"month_to_month": 1.0, "one_year": 0.4, "two_year": 0.15}
    ).values

    # Traits that drive HOW a customer responds to an offer, deliberately
    # made close to ORTHOGONAL to baseline churn risk. In a real telco
    # these are things a plain risk model never sees: price sensitivity
    # (do they actually care about the discount?) and brand attachment
    # (are they loyal enough that an unsolicited retention call annoys
    # them rather than helps?). This is what makes uplift modeling add
    # value beyond a risk score -- if persuadability were just a proxy
    # for risk, a risk-sorted list would already be a good targeting
    # policy, which is often NOT true in real campaigns.
    #
    # In production these would come from real observable proxies, e.g.:
    #   price_sensitivity  <- historical coupon/promo redemption rate,
    #                          price-plan downgrade history
    #   brand_attachment   <- loyalty-program tenure, NPS survey score,
    #                          referral activity
    price_sensitivity = rng.beta(2, 2, n_customers)      # 0-1, ~symmetric
    brand_attachment = rng.beta(2, 2, n_customers)        # 0-1, ~symmetric

    # ---------------------------------------------------------------
    # 2. Random treatment assignment (this IS the randomized experiment)
    # ---------------------------------------------------------------
    treatment = rng.binomial(1, 0.5, n_customers)

    # ---------------------------------------------------------------
    # 3. Baseline churn probability (control-arm potential outcome),
    #    logistic function of features
    # ---------------------------------------------------------------
    z_base = (
        -1.4
        + 1.6 * contract_risk
        + 0.02 * num_support_calls * 6
        - 0.28 * satisfaction_score
        + 0.012 * monthly_charge
        - 0.010 * tenure_months
        + 0.55 * competitor_offer_seen
        - 0.35 * has_autopay
    )
    p_churn_control = 1 / (1 + np.exp(-z_base))
    p_churn_control = p_churn_control.clip(0.02, 0.95)

    # ---------------------------------------------------------------
    # 4. Individual treatment effect (ITE) on churn PROBABILITY.
    #    Negative = offer reduces churn (good). Positive = offer backfires.
    #    Structure controlled by `heterogeneity`.
    # ---------------------------------------------------------------
    if heterogeneity == "broad_smooth":
        persuadable_pull = (
            0.55 * price_sensitivity
            + 0.10 * contract_risk
            + 0.08 * ((num_support_calls >= 1) & (num_support_calls <= 3)).astype(float)
        )
        sleeping_dog_pull = 0.45 * brand_attachment * (1 - competitor_offer_seen) * (1 - price_sensitivity)
        noise_sd = 0.05

    elif heterogeneity == "sparse_sharp":
        # Narrow, threshold-defined persuadable subgroup with a LARGER
        # effect concentrated in it -- the case S-learner regularization
        # is expected to struggle with. Thresholds tuned so each core
        # subgroup is ~10-12% of the population (vs. ~40% "broad_smooth").
        is_core_persuadable = (
            (price_sensitivity > 0.6) & (contract_type == "month_to_month") & (tenure_months < 30)
        ).astype(float)
        persuadable_pull = 1.35 * is_core_persuadable  # big effect, but only ~this narrow group
        is_core_sleeping_dog = (
            (brand_attachment > 0.6) & (competitor_offer_seen == 0) & (price_sensitivity < 0.4)
        ).astype(float)
        sleeping_dog_pull = 0.70 * is_core_sleeping_dog
        noise_sd = 0.05

    elif heterogeneity == "small_noisy":
        # Same broad/smooth structure as the default, but scaled down and
        # with much higher idiosyncratic noise relative to the signal.
        persuadable_pull = 0.5 * (
            0.55 * price_sensitivity
            + 0.10 * contract_risk
            + 0.08 * ((num_support_calls >= 1) & (num_support_calls <= 3)).astype(float)
        )
        sleeping_dog_pull = 0.5 * (0.45 * brand_attachment * (1 - competitor_offer_seen) * (1 - price_sensitivity))
        noise_sd = 0.22

    else:
        raise ValueError(f"Unknown heterogeneity mode: {heterogeneity}")

    # Lost-cause dampener: customers with many support calls (already
    # fed up) are numb to the offer -> effect shrinks toward 0.
    lost_cause_dampener = np.where(num_support_calls >= 4, 0.6, 1.0)

    ite_logit_shift = (-persuadable_pull + sleeping_dog_pull) * lost_cause_dampener
    ite_logit_shift += rng.normal(0, noise_sd, n_customers)  # idiosyncratic noise

    z_treated = z_base + ite_logit_shift
    p_churn_treated = (1 / (1 + np.exp(-z_treated))).clip(0.02, 0.95)

    # Ground-truth ITE in probability space (for validation only --
    # a real analyst would NEVER have this column)
    true_ite = p_churn_treated - p_churn_control

    # ---------------------------------------------------------------
    # 5. Realize the SINGLE observed outcome per customer, consistent
    #    with the arm they were actually assigned to (fundamental
    #    problem of causal inference: we throw away the other potential
    #    outcome exactly like reality would)
    # ---------------------------------------------------------------
    p_observed = np.where(treatment == 1, p_churn_treated, p_churn_control)
    churn = rng.binomial(1, p_observed)

    # Offer cost only incurred when treated (a real business cost)
    offer_cost = np.where(treatment == 1, 15.0, 0.0)  # $15 discount/call cost
    clv_if_retained = monthly_charge * 12  # rough 12-month customer value

    df = pd.DataFrame({
        "customer_id": np.arange(1, n_customers + 1),
        "tenure_months": tenure_months.round(1),
        "monthly_charge": monthly_charge.round(2),
        "num_support_calls": num_support_calls,
        "contract_type": contract_type,
        "has_autopay": has_autopay,
        "satisfaction_score": satisfaction_score.round(2),
        "data_usage_gb": data_usage_gb.round(1),
        "competitor_offer_seen": competitor_offer_seen,
        "price_sensitivity": price_sensitivity.round(3),
        "brand_attachment": brand_attachment.round(3),
        "treatment": treatment,            # 1 = received retention offer
        "churn": churn,                    # OBSERVED outcome only
        "offer_cost": offer_cost,
        "clv_if_retained": clv_if_retained.round(2),
        # ground truth, kept separate for the validation step only:
        "_true_p_churn_control": p_churn_control.round(4),
        "_true_p_churn_treated": p_churn_treated.round(4),
        "_true_ite": true_ite.round(4),
    })
    return df


if __name__ == "__main__":
    df = generate_telco_uplift_data()
    out_path = "/home/claude/uplift_project/data/telco_retention_rct.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df):,} rows to {out_path}")
    print("\nTreatment balance check (should be ~50/50, confirms randomization):")
    print(df["treatment"].value_counts(normalize=True))
    print("\nObserved churn rate by arm (naive comparison, biased view only):")
    print(df.groupby("treatment")["churn"].mean())
    print("\nGround-truth archetype mix (hidden from the model, used later for validation):")
    ite = df["_true_ite"]
    print(pd.cut(
        ite, bins=[-1, -0.05, 0.0, 1],
        labels=["Persuadable (helps)", "Neutral (no effect)", "Sleeping Dog (harms)"]
    ).value_counts(normalize=True).round(3))

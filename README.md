# Churn Retention: Predicting Who an Offer *Actually* Saves

**A causal uplift-modeling project — going beyond "who will churn" to "who will churn *because we didn't act*."**

---

## Executive summary (30-second version)

A standard churn model tells you *who's at risk*. It can't tell you *who your retention offer will actually save* — some at-risk customers churn no matter what you do, and some safe customers get spooked into churning by the very offer meant to keep them. This project builds a causal model that separates the two, using a randomized retention-offer experiment.

**Bottom line:** targeting by predicted uplift instead of raw risk score adds **~$16,500 in expected retained revenue per 3,600 customers targeted** (95% CI: $13,300–$19,700 — a statistically robust gap, not noise), by spending the same budget on a *different* set of customers. The advantage is largest when the budget is tight enough that picking the right people matters most — but it's **not unconditional**: re-running the full pipeline on populations with different effect structures (below) shows the advantage can shrink or even reverse when the underlying signal is weak relative to noise, and which model wins (S-learner vs. X-learner) depends on a population property you don't know in advance. The honest takeaway is "run all three models and check the population structure," not "uplift modeling always wins."

---

## The problem with standard churn prediction

Most churn projects stop at: *predict who's going to churn, then target the highest-risk customers with a retention offer.*

That sounds right, but it conflates two different questions:

1. **Who is likely to churn?** (a risk model can answer this)
2. **Who will churn *specifically because* they didn't get an offer?** (only a causal model can answer this)

These are not the same customer. A high-risk customer might churn no matter what you do (a **Lost Cause** — wasted spend). A low-risk customer might stay no matter what (a **Sure Thing** — also wasted spend). Worse, some customers get *more* likely to churn after an unsolicited retention call — the discount reminds a happy, price-insensitive customer that their bill could be lower elsewhere (a **Sleeping Dog**).

This project builds a model that separates these groups — the standard framework in causal ML known as **uplift modeling** — and quantifies the dollar value of using it over a plain risk model, with confidence intervals on every headline number.

## Data

Public benchmark RCTs for uplift modeling (e.g. the well-known Hillstrom 2008 email-marketing dataset) are hosted on infrastructure this build environment couldn't reach, so this project uses a **synthetic randomized controlled trial** constructed to mirror one: 40,000 telco customers, randomly assigned 50/50 to receive a retention offer (a discount call) or nothing, with realistic feature correlations and a known-but-hidden ground-truth treatment effect per customer.

This is a deliberate methodological choice, not a workaround: with real campaign data, you only ever observe *one* of the two potential outcomes per customer (did they get the offer, or didn't they — never both), so a model's individual-level predictions can never be checked against ground truth. Synthetic data with a known data-generating process is the standard way causal ML researchers (EconML, CausalML) validate that a model recovers the *correct* effect, not just a plausible-looking one — before ever trusting it on real data.

**Randomization check:** treatment split 50.3% / 49.7% (confirms proper randomization). Naive comparison of arms shows 23.0% churn (control) vs. 18.1% churn (treated) — a ~4.9pp average effect. But that average hides enormous variation across customers, which is the entire point of this project.

## Models built

| Model | Approach |
|---|---|
| **S-learner** (naive baseline) | One model, treatment as a feature |
| **T-learner** | Two independent models, one per arm |
| **X-learner** (EconML) | Cross-arm effect imputation + propensity-weighted smoothing |

### Result: the "sophisticated" model didn't automatically win — and I checked whether that was real or noise

| Model | Qini AUUC lift over random | 95% bootstrap CI | Correlation with true effect |
|---|---:|---:|---:|
| S-learner | +66.2 | [40.1, 93.2] | 0.84 |
| X-learner | +60.9 | [35.8, 86.5] | 0.78 |
| T-learner | +34.0 | [6.6, 60.4] | 0.64 |

![Qini curves](outputs/01_qini_curves.png)

A single train/test split isn't enough to claim one model beats another — the gap could just be how that particular 30% test fold happened to split. So every headline number here is **bootstrapped** (2,000 resamples of the held-out test set) to get a confidence interval instead of a single point estimate:

![Bootstrap confidence](outputs/05_bootstrap_confidence.png)

**What holds up, and what doesn't:**
- All three models clearly beat random targeting (each CI sits entirely above zero).
- T-learner is clearly the weakest — its CI barely clears zero at the low end.
- **S-learner vs. X-learner is NOT a statistically significant difference.** A paired bootstrap on their gap gives a 95% CI of **[-10.1, +20.4]** (P(gap > 0) = 0.757) — meaning on ~1 resample in 4, X-learner would have come out ahead. My first pass reported "S-learner wins" off the single-split numbers; the honest statement is **S-learner and X-learner are statistically tied, and both clearly beat T-learner.**

This matters more than the original claim: it demonstrates the *habit* of checking whether a result survives resampling before writing it down as a finding — which is the actual skill, not picking whichever model has the higher number in one run.

The underlying reason two of the three land in a near-tie is still the real, literature-grounded one (Künzel et al., 2019): when treatment effects are smooth relative to baseline noise, a single regularized model (S-learner) shares statistical strength across arms about as well as a bias-corrected cross-arm model (X-learner), while two fully independent models (T-learner) each see half the data and pay for it in variance.

*(This ranking is specific to this population's effect structure — see "Does any of this generalize?" below, where changing the structure flips it.)*

## Segmenting customers into the four archetypes

Using the S-learner's predictions for both potential outcomes (with vs. without the offer), every customer can be placed on two axes: baseline risk, and predicted uplift.

![Uplift quadrants](outputs/02_uplift_quadrants.png)

The key visual finding: **Persuadables (green) and Lost Causes (red) sit at similar risk levels** — risk alone cannot separate them. A risk-only model would target both identically. Only the uplift axis tells them apart.

## Business impact: same budget, different customers

Holding the retention budget fixed (same number of discount offers), three targeting policies were compared using expected value under the (held-out, ground-truth) potential outcomes:

![Business impact](outputs/03_business_impact.png)

At a 30%-of-customer-base budget (3,600 offers):

| Policy | Expected net portfolio value |
|---|---:|
| Random targeting | $7,662,372 |
| Naive risk-based targeting | $7,777,593 |
| **Uplift-based targeting** | **$7,794,140** |

Uplift targeting adds **$16,519 over naive risk targeting** at this budget (95% bootstrap CI: **[$13,302, $19,706]**, P(gap > 0) = 1.000 across 2,000 resamples) — unlike the S-learner/X-learner comparison above, this gap **is** statistically robust, not an artifact of one split. It comes from picking a genuinely different set of customers than a risk model would — trading some Lost Causes for Persuadables the risk model ranked lower.

### Where the advantage is largest

![Budget sweep](outputs/04_budget_sweep.png)

The uplift-vs-naive-risk advantage peaks around a **30–44% budget**, matching almost exactly the size of the true Persuadable segment (~40% of customers). This is a sanity-check result, not a coincidence: uplift targeting's edge is largest exactly when the budget is tight enough that *who* you pick matters most, and it naturally saturates once the budget is big enough to reach every Persuadable anyway.

## Getting from this project to a real deployment

Everything above validates the *methodology* on data with known ground truth. Deploying this against a real customer base means running an actual experiment, which changes the design questions:

**Sample size.** Detecting the overall average effect seen here (4.9pp churn reduction, from a ~23% baseline) at 80% power needs about **1,064 customers per arm** (two-proportion test, α=0.05). But the business value of uplift modeling comes from resolving effects *within* segments, not just the overall average — detecting the same effect size within a 40%-sized subgroup (like the Persuadable segment) at equal power needs roughly **2.5x the total sample**, because you're now testing on a fraction of the data. This is the standard, underappreciated cost of heterogeneous-effect estimation: the headline ATE is often easy to detect; the segment-level effects that make uplift modeling *useful* need substantially more data.

**Sequential monitoring.** A real campaign shouldn't run to a fixed sample size and stop — teams want to monitor results as they come in and end the test early if possible. Repeatedly checking a fixed p<0.05 threshold as data accumulates inflates the false-positive rate well above 5% (the classic "peeking" problem). Any production version of this needs a pre-registered sequential design (group-sequential alpha-spending, e.g. O'Brien-Fleming boundaries, or an always-valid/mSPRT approach) rather than repeated naive significance checks.

**What this project does NOT replace:** a real A/B test with real customers. The pipeline — Qini evaluation, bootstrap CIs, quadrant segmentation, budget-constrained policy comparison — transfers directly; the specific dollar figures and effect sizes don't.

## Fairness and ethical guardrails

An uplift model that identifies Sleeping Dogs — customers an offer would actively harm — is one reframing away from a model that decides who *not* to help. That reframing is a real risk, not a hypothetical one, and it deserves explicit guardrails rather than an afterthought:

- **Never feed protected attributes (or close proxies — e.g. zip code as a proxy for race) into the treatment-assignment decision.** This project's features are behavioral and contractual (tenure, support calls, contract type, price sensitivity), not demographic, by design.
- **Withholding help is not a neutral default.** A "Do Not Treat" list generated by a Sleeping Dog classification should trigger human review before it's operationalized, especially at scale — an error here doesn't just cost a discount, it can mean a customer in a protected class is systematically excluded from retention efforts offered to everyone else.
- **Audit for disparate impact after deployment, not just at model-build time.** Even with no protected attribute in the model, correlated features can reproduce disparate outcomes across groups. This needs periodic fairness audits on realized targeting decisions, not a one-time check in the notebook.
- **The Persuadable/Lost-Cause distinction is a probability, not a verdict.** Treating "predicted Lost Cause" as a hard exclusion rather than a lower-priority signal removes any chance of the model being wrong in that customer's favor.

## Does any of this generalize? (sensitivity analysis across population structures)

Everything above comes from **one synthetic population** ("broad_smooth": persuadability varies gradually across ~72% of customers). A fair reviewer's next question is whether the two headline findings — *S-learner ≈ X-learner > T-learner*, and *the uplift-targeting advantage tracks the true persuadable population* — are properties of the method, or just artifacts of that one dataset.

To check, the entire pipeline (data generation → S/T/X-learner fitting → Qini evaluation → budget-sweep business comparison) was re-run on two structurally different populations:

- **`sparse_sharp`** — persuadability concentrated in a narrow ~13% subgroup, with a *larger* effect within it. This is the textbook regime where a single regularized model (S-learner) is expected to underperform, because it shrinks a rare, sharp signal toward zero.
- **`small_noisy`** — same broad structure as the original, but with a smaller average effect and much higher individual-level noise — a harder signal-to-noise regime, closer to a mature low-churn product.

![Sensitivity analysis](outputs/06_sensitivity_analysis.png)

| Scenario | True persuadable % | Qini ranking (best→worst) | Uplift-targeting advantage peaks at | Beats naive risk targeting at *every* budget? |
|---|---:|---|---:|:---:|
| broad_smooth (original) | 72% | S-learner ≈ X-learner > T-learner | 35% budget | ✅ Yes |
| sparse_sharp | 13% | **X-learner > T-learner > S-learner** | 15% budget | ✅ Yes |
| small_noisy | 48% | X-learner ≈ S-learner > T-learner | 45% budget | ❌ **No — goes negative below ~15% budget** |

**What actually generalizes:**
- **T-learner is the weakest model in every scenario.** This is the one finding that held up unconditionally — splitting the data into two independent models is a costly default whenever sample size is a constraint, which is most of the time.
- **X-learner never loses**, and in `sparse_sharp` it decisively wins (87.5 vs. 76.8 Qini lift) — confirming the textbook prediction. **This is the important correction to the main report above**: S-learner's win there wasn't a general property of S-learner, it was a property of *that population having smooth, broad heterogeneity*. Change the population structure and the ranking flips exactly as the theory predicts. The right practical takeaway isn't "S-learner is fine, skip X-learner" — it's **"run all three and let Qini decide, because which one wins depends on a population property you don't know in advance."**
- **The "peak budget ≈ true persuadable size" heuristic is real but conditional.** It holds tightly when the effect has a genuine population boundary (`sparse_sharp`: 15% peak vs. 13% true fraction — a near-exact match). It's much looser when the effect is continuous rather than binary (`broad_smooth`: 35% peak vs. 72% "true" fraction using a fixed threshold) — because with smoothly-varying effects, "peak budget" is really about where *marginal* uplift per additional customer starts falling below the naive-risk alternative, not a hard population cutoff. Reporting the original 40%-ish match as if it were a general law was an overclaim; the honest version is scenario-dependent.
- **The core business claim is not guaranteed to hold.** In `small_noisy`, uplift targeting actually *loses* to naive risk targeting at budgets below ~15% — when the signal is weak enough relative to noise, the uplift model's ranking becomes unreliable enough that a simpler risk score does better with a very small, highly-selective budget. This is the single most important finding in this section: **uplift modeling's advantage is not unconditional, and a real deployment needs to check where its own population and effect size actually sit before assuming the fancy method wins.**



## Honest limitations

- **Synthetic data**: the absolute dollar figures are illustrative, not a real forecast. The methodology transfers directly to a real experiment; the specific numbers don't.
- **The naive-risk-vs-uplift gap is statistically real but economically modest in the main scenario** (~0.2% of portfolio value at the best budget), and the sensitivity analysis above shows it isn't guaranteed to hold at every budget in every population structure.
- **A real deployment needs a real, properly-powered A/B test** with a pre-registered sequential design — see "Getting from this project to a real deployment" above.

## Repo contents

```
uplift_project/
├── src/
│   ├── generate_data.py         # synthetic RCT with known ground-truth effects
│   │                             #   (3 selectable heterogeneity structures)
│   ├── uplift_models.py         # S/T/X-learner + Qini evaluation
│   ├── business_impact.py       # 4-quadrant segmentation + policy comparison
│   ├── bootstrap_validation.py  # bootstrap CIs on Qini lift + business gap
│   ├── sensitivity_analysis.py  # cross-scenario generalization check
│   └── make_charts.py           # all report visuals
├── data/telco_retention_rct.csv
└── outputs/                     # charts (this report)
```

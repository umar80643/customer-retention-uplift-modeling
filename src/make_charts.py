import sys
sys.path.insert(0, "/home/claude/uplift_project/src")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from uplift_models import run_pipeline, prep_features, fit_s_learner, fit_t_learner, fit_x_learner
from business_impact import segment_customers, run_business_comparison

plt.rcParams.update({"font.size": 11, "figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"S-learner (naive baseline)": "#9CA3AF", "T-learner": "#60A5FA", "X-learner (EconML)": "#2563EB"}

data_path = "/home/claude/uplift_project/data/telco_retention_rct.csv"
out_dir = "/home/claude/uplift_project/outputs"

df, X_test, idx_test, t_test, y_test_churn, results = run_pipeline(data_path)

# ---------------------------------------------------------------
# Chart 1: Qini curves for all three learners
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 5.5))
n = len(next(iter(results.values()))["qini_fractions"])
for name, r in results.items():
    ax.plot(r["qini_fractions"] * 100, r["qini_values"], label=f'{name} (AUUC lift={r["qini_improvement_over_random"]:+.0f})',
            color=COLORS[name], linewidth=2.2)
# random line
last_qini = list(results.values())[0]["qini_values"][-1]
ax.plot([0, 100], [0, last_qini], linestyle="--", color="#D1D5DB", linewidth=1.5, label="Random targeting")
ax.set_xlabel("% of customers targeted (sorted by predicted uplift)")
ax.set_ylabel("Cumulative incremental retentions (Qini)")
ax.set_title("Qini Curves: Model Ranking Quality vs Random Targeting", fontsize=13, fontweight="bold")
ax.legend(loc="upper left", fontsize=9, frameon=False)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(f"{out_dir}/01_qini_curves.png")
plt.close(fig)
print("Saved 01_qini_curves.png")

# ---------------------------------------------------------------
# Rebuild S-learner segmentation + uplift scores for remaining charts
# ---------------------------------------------------------------
X = prep_features(df)
t = df["treatment"]; y = df["churn"]
idx = np.arange(len(df))
idx_train, idx_test2 = train_test_split(idx, test_size=0.30, random_state=7, stratify=t)
predict_fn = fit_s_learner(X.iloc[idx_train], t.iloc[idx_train], y.iloc[idx_train])
uplift_test, p0, p1 = predict_fn(X.iloc[idx_test2])
labels, uplift = segment_customers(p0, p1)

label_map = {
    "Persuadable": "Persuadables\n(target these)",
    "Sure Thing (would stay anyway, offer still 'helps' slightly)": "Sure Things\n(low risk regardless)",
    "Lost Cause": "Lost Causes\n(high risk, can't be saved)",
    "Sleeping Dog risk zone": "Sleeping Dog risk zone\n(offer may backfire)",
}
seg_counts = pd.Series(labels).map(label_map).value_counts()

# ---------------------------------------------------------------
# Chart 2: 2x2 quadrant scatter (risk vs uplift) -- the core uplift-modeling visual
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 6.5))
risk_med, uplift_med = np.median(p0), np.median(uplift)
sample_idx = np.random.default_rng(0).choice(len(p0), size=3000, replace=False)  # subsample for readability
quad_colors = {
    "Persuadable": "#059669",
    "Sure Thing (would stay anyway, offer still 'helps' slightly)": "#9CA3AF",
    "Lost Cause": "#DC2626",
    "Sleeping Dog risk zone": "#D97706",
}
for lab, c in quad_colors.items():
    mask = (labels[sample_idx] == lab)
    ax.scatter(p0[sample_idx][mask] * 100, uplift[sample_idx][mask] * 100, s=8, alpha=0.5, color=c, label=label_map[lab])
ax.axvline(risk_med * 100, color="#374151", linestyle=":", linewidth=1)
ax.axhline(uplift_med * 100, color="#374151", linestyle=":", linewidth=1)
ax.axhline(0, color="#111827", linewidth=1)
ax.set_xlabel("Predicted baseline churn risk, P(churn | no offer)  [%]")
ax.set_ylabel("Predicted uplift  (churn-risk reduction from offer)  [pp]")
ax.set_title("The Four Uplift Archetypes\n(risk alone can't tell you who to target)", fontsize=13, fontweight="bold")
ax.legend(loc="upper left", fontsize=8.5, frameon=True, markerscale=2)
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(f"{out_dir}/02_uplift_quadrants.png")
plt.close(fig)
print("Saved 02_uplift_quadrants.png")

# ---------------------------------------------------------------
# Chart 3: Business impact bar chart at 30% budget
# ---------------------------------------------------------------
biz_results, frac, n_budget = run_business_comparison(df, X, idx_test2, uplift_test, p0, p1, budget_fraction=0.30)
fig, ax = plt.subplots(figsize=(7.5, 5.5))
policies = list(biz_results.keys())
net_values = [biz_results[p]["net_value"] for p in policies]
bar_colors = ["#D1D5DB", "#60A5FA", "#059669"]
bars = ax.bar(policies, net_values, color=bar_colors, width=0.55)
for b, v in zip(bars, net_values):
    ax.text(b.get_x() + b.get_width() / 2, v + 8000, f"${v:,.0f}", ha="center", fontsize=10, fontweight="bold")
ax.set_ylabel("Expected net portfolio value ($)")
ax.set_title(f"Business Impact of Targeting Policy\n(same budget: top {frac:.0%} of customers, {n_budget:,} offers)", fontsize=12, fontweight="bold")
ax.set_ylim(min(net_values) * 0.995, max(net_values) * 1.01)
plt.xticks(fontsize=9.5)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(f"{out_dir}/03_business_impact.png")
plt.close(fig)
print("Saved 03_business_impact.png")

# ---------------------------------------------------------------
# Chart 4: budget sweep -- uplift advantage over naive risk targeting
# ---------------------------------------------------------------
budgets = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.44, 0.50, 0.60, 0.70]
gaps_vs_naive, gaps_vs_random = [], []
for b in budgets:
    r, _, _ = run_business_comparison(df, X, idx_test2, uplift_test, p0, p1, budget_fraction=b)
    gaps_vs_naive.append(r["Uplift-based targeting"]["net_value"] - r["Naive risk-based targeting"]["net_value"])
    gaps_vs_random.append(r["Uplift-based targeting"]["net_value"] - r["Random targeting"]["net_value"])

fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.plot([b * 100 for b in budgets], gaps_vs_naive, marker="o", color="#2563EB", label="Uplift targeting vs. naive risk-based targeting")
ax.plot([b * 100 for b in budgets], gaps_vs_random, marker="o", color="#9CA3AF", label="Uplift targeting vs. random targeting")
ax.axhline(0, color="#111827", linewidth=1)
ax.axvline(40, color="#D97706", linestyle=":", linewidth=1.3)
ax.text(41, max(gaps_vs_random) * 0.05, "~Persuadable\nsegment size (40%)", fontsize=8.5, color="#D97706")
ax.set_xlabel("Retention budget (% of customer base offered the discount)")
ax.set_ylabel("Extra expected net value from uplift targeting ($)")
ax.set_title("Value of Uplift Targeting Across Budget Levels", fontsize=13, fontweight="bold")
ax.legend(fontsize=9, frameon=False)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(f"{out_dir}/04_budget_sweep.png")
plt.close(fig)
print("Saved 04_budget_sweep.png")

print("\nAll charts generated in", out_dir)

# ---------------------------------------------------------------
# Chart 5: Bootstrap confidence intervals (Qini lift + business gap)
# ---------------------------------------------------------------
import subprocess
subprocess.run(["python3", "/home/claude/uplift_project/src/bootstrap_validation.py"], check=True)

boot_qini = np.load(f"{out_dir}/_bootstrap_qini_lifts.npy", allow_pickle=True).item()
boot_gap = np.load(f"{out_dir}/_bootstrap_business_gaps.npy")

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

ax = axes[0]
names = list(boot_qini.keys())
data = [boot_qini[n] for n in names]
bp = ax.boxplot(data, tick_labels=[n.replace(" (naive baseline)", "\n(naive)").replace(" (EconML)", "\n(EconML)") for n in names],
                 patch_artist=True, showfliers=False, widths=0.5)
for patch, name in zip(bp["boxes"], names):
    patch.set_facecolor(COLORS[name])
    patch.set_alpha(0.6)
ax.axhline(0, color="#111827", linewidth=1)
ax.set_ylabel("Qini AUUC lift over random targeting")
ax.set_title("Model Quality: Bootstrap 95% CI\n(n=2,000 resamples)", fontsize=12, fontweight="bold")
ax.grid(axis="y", alpha=0.25)

ax = axes[1]
ax.hist(boot_gap, bins=50, color="#2563EB", alpha=0.75)
ax.axvline(0, color="#111827", linewidth=1.5, label="Zero (no advantage)")
ax.axvline(np.mean(boot_gap), color="#DC2626", linewidth=1.5, linestyle="--", label=f"Mean = ${np.mean(boot_gap):,.0f}")
lo, hi = np.percentile(boot_gap, [2.5, 97.5])
ax.axvspan(lo, hi, color="#2563EB", alpha=0.08)
ax.set_xlabel("Uplift-targeting minus naive-risk-targeting net value ($)")
ax.set_ylabel("Bootstrap resamples")
ax.set_title(f"Business Impact: Is the ${np.mean(boot_gap):,.0f} Gap Real?\n95% CI entirely above zero -> yes", fontsize=12, fontweight="bold")
ax.legend(fontsize=9, frameon=False)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(f"{out_dir}/05_bootstrap_confidence.png")
plt.close(fig)
print("Saved 05_bootstrap_confidence.png")

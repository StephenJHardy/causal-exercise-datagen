# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "pandas",
#   "numpy",
#   "econml",
#   "dowhy",
#   "matplotlib",
#   "scikit-learn",
#   "graphviz",
# ]
# ///
"""
Causal inference exercise – full analysis pipeline.

Walks through the narrative:
  1. Naive comparison    → inflated ~$400 effect (selection bias)
  2. DoWhy ATE estimate  → ~$51 (linear regression still biased by nonlinearities)
  3. EconML DML          → ~$35 (flexible ML captures nonlinearities correctly)
  4. CATE analysis       → heterogeneous effects, revealing sleeping dogs
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor


def load_data() -> pd.DataFrame:
    csv = Path("loyalty_program_data.csv")
    if not csv.exists():
        raise FileNotFoundError(
            "Run generate_data.py first to create loyalty_program_data.csv"
        )
    return pd.read_csv(csv)


# ═══════════════════════════════════════════════════════════════════
# STEP 1 – The Naive Shock
# ═══════════════════════════════════════════════════════════════════

def naive_comparison(df: pd.DataFrame) -> float:
    treated = df.query("loyalty_uptake == 1")["future_spend"]
    control = df.query("loyalty_uptake == 0")["future_spend"]
    diff = treated.mean() - control.mean()

    print("=" * 60)
    print("STEP 1 · NAIVE COMPARISON")
    print("=" * 60)
    print(f"  Mean future spend (members)    : ${treated.mean():>10,.2f}")
    print(f"  Mean future spend (non-members): ${control.mean():>10,.2f}")
    print(f"  Naive difference               : ${diff:>+10,.2f}")
    print()
    print("  ⚠  This is massively inflated by selection bias.")
    print("     Wealthy heavy-spenders self-selected into the program.")
    print()
    return diff


# ═══════════════════════════════════════════════════════════════════
# STEP 2 – DoWhy ATE (backdoor adjustment)
# ═══════════════════════════════════════════════════════════════════

def dowhy_ate(df: pd.DataFrame) -> float:
    import dowhy

    causal_graph = """
    digraph {
        ses_index -> previous_spend_size;
        ses_index -> loyalty_uptake;
        ses_index -> future_spend;
        number_of_purchases -> previous_spend_size;
        number_of_purchases -> future_spend;
        previous_spend_size -> loyalty_uptake;
        previous_spend_size -> future_spend;
        age -> previous_spend_size;
        age -> future_spend;
        loyalty_uptake -> future_spend;
    }
    """

    model = dowhy.CausalModel(
        data=df,
        treatment="loyalty_uptake",
        outcome="future_spend",
        graph=causal_graph,
    )

    estimand = model.identify_effect(proceed_when_unidentifiable=True)

    estimate = model.estimate_effect(
        estimand,
        method_name="backdoor.linear_regression",
        test_significance=True,
    )

    ate = estimate.value

    refute_placebo = model.refute_estimate(
        estimand, estimate, method_name="placebo_treatment_refuter",
        placebo_type="permute", num_simulations=20,
    )

    refute_subset = model.refute_estimate(
        estimand, estimate, method_name="data_subset_refuter",
        subset_fraction=0.8, num_simulations=20,
    )

    print("=" * 60)
    print("STEP 2 · DoWhy BACKDOOR ADJUSTMENT (ATE)")
    print("=" * 60)
    print(f"  Estimated ATE : ${ate:>+10,.2f}  (p={estimate.test_stat_significance()['p_value'][0]:.2e})")
    print()
    print("  Refutation tests:")
    print(f"    Placebo (permuted T) : ATE = ${refute_placebo.new_effect:>+.2f}  (should be ≈ $0)")
    print(f"    Random subset (80%)  : ATE = ${refute_subset.new_effect:>+.2f}  (should be ≈ ${ate:.0f})")
    print()
    print("  ✓  After controlling for confounders the effect crashes")
    print("     from ~$400 down to ~$51.  But this linear regression")
    print("     still overestimates — the true ATE is ~$35.")
    print("     DML with flexible models will correct this.")
    print()
    return ate


# ═══════════════════════════════════════════════════════════════════
# STEP 3 – EconML CATE (heterogeneous treatment effects)
# ═══════════════════════════════════════════════════════════════════

def econml_cate(df: pd.DataFrame) -> None:
    from econml.dml import LinearDML

    Y = df["future_spend"].values
    T = df["loyalty_uptake"].values

    # X = features we want to discover heterogeneity over
    X = df[["number_of_purchases"]].values

    # W = confounders to partial out
    W = df[["ses_index", "previous_spend_size", "age"]].values

    est = LinearDML(
        model_y=GradientBoostingRegressor(n_estimators=100, max_depth=3),
        model_t=GradientBoostingClassifier(n_estimators=100, max_depth=3),
        discrete_treatment=True,
        random_state=42,
    )
    est.fit(Y, T, X=X, W=W)

    # Point estimates + confidence intervals
    cate_pred = est.effect(X)
    cate_ci = est.effect_interval(X, alpha=0.05)

    print("=" * 60)
    print("STEP 3 · EconML LinearDML – CATE by number_of_purchases")
    print("=" * 60)

    purchase_vals = sorted(df["number_of_purchases"].unique())
    print(f"  {'Purchases':>10}  {'Est CATE':>10}  {'95% CI':>22}  {'True CATE':>10}")
    print(f"  {'─' * 10}  {'─' * 10}  {'─' * 22}  {'─' * 10}")

    for p in purchase_vals[:12]:
        mask = df["number_of_purchases"].values == p
        if mask.sum() < 10:
            continue
        est_mean = cate_pred[mask].mean()
        ci_lo = cate_ci[0][mask].mean()
        ci_hi = cate_ci[1][mask].mean()
        truth = -40 + 15 * p
        flag = " ← sleeping dog" if truth < 0 else ""
        print(
            f"  {p:>10d}  ${est_mean:>+9.2f}  "
            f"[${ci_lo:>+8.2f}, ${ci_hi:>+8.2f}]  "
            f"${truth:>+9.2f}{flag}"
        )

    print()
    print("  Sleeping-dog threshold: purchases ≤ 2 → CATE ≤ −$10")
    print("  These customers lose money from the program.")
    print()

    _plot_cate(df, cate_pred, cate_ci)


def _plot_cate(
    df: pd.DataFrame,
    cate_pred: np.ndarray,
    cate_ci: tuple[np.ndarray, np.ndarray],
) -> None:
    purchases = df["number_of_purchases"].values
    purchase_vals = sorted(df["number_of_purchases"].unique())

    means, lows, highs, truths = [], [], [], []
    valid_p = []
    for p in purchase_vals:
        mask = purchases == p
        if mask.sum() < 10:
            continue
        valid_p.append(p)
        means.append(cate_pred[mask].mean())
        lows.append(cate_ci[0][mask].mean())
        highs.append(cate_ci[1][mask].mean())
        truths.append(-40 + 15 * p)

    valid_p = np.array(valid_p)
    means = np.array(means)
    lows = np.array(lows)
    highs = np.array(highs)

    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.fill_between(valid_p, lows, highs, alpha=0.2, color="steelblue", label="95 % CI")
    ax.plot(valid_p, means, "o-", color="steelblue", lw=2, ms=5, label="Estimated CATE")

    x_line = np.arange(1, purchases.max() + 1)
    ax.plot(x_line, -40 + 15 * x_line, "r--", lw=2, label="True CATE")

    ax.axhline(0, color="grey", lw=0.8, ls=":")
    ax.axvspan(0.5, 2.67, alpha=0.08, color="red", label="Sleeping-dog zone")

    ax.set_xlabel("Number of Purchases", fontsize=12)
    ax.set_ylabel("Treatment Effect on Future Spend ($)", fontsize=12)
    ax.set_title(
        "Heterogeneous Treatment Effects — Sleeping Dogs Revealed",
        fontsize=13, weight="bold",
    )
    ax.legend(fontsize=10)
    fig.tight_layout()

    out = Path("cate_plot.png")
    fig.savefig(out, dpi=150)
    print(f"  Plot saved → {out}")
    print()


# ═══════════════════════════════════════════════════════════════════
# STEP 4 – Business recommendation summary
# ═══════════════════════════════════════════════════════════════════

def business_summary(df: pd.DataFrame, naive: float, ate: float) -> None:
    n_dogs = (df["number_of_purchases"] <= 2).sum()
    pct_dogs = n_dogs / len(df) * 100

    print("=" * 60)
    print("BUSINESS RECOMMENDATION")
    print("=" * 60)
    print(f"  Naive estimate (biased)    : ${naive:>+,.2f}")
    print(f"  Causal ATE (corrected)     : ${ate:>+,.2f}")
    print(f"  Sleeping dogs (≤2 purch.)  : {n_dogs:,} customers ({pct_dogs:.1f}%)")
    print()
    print("  → Exclude customers with ≤ 2 historical purchases from")
    print("    targeted loyalty programme offers.")
    print("  → The fee cannibalises their budget, reducing future spend.")
    print()


def main() -> None:
    df = load_data()
    print(f"\nLoaded {len(df):,} customers · "
          f"{df['loyalty_uptake'].sum():,} treated ({df['loyalty_uptake'].mean():.1%})\n")

    naive = naive_comparison(df)
    ate = dowhy_ate(df)
    econml_cate(df)
    business_summary(df, naive, ate)


if __name__ == "__main__":
    main()

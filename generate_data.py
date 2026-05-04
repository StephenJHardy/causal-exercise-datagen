# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "pandas",
#   "numpy",
# ]
# ///
"""
Generates synthetic data for the Premium Loyalty Program causal inference exercise.

Engineered with three traps:
  1. Selection Bias   – wealthy heavy-spenders self-select into the program
  2. Regularization   – future spend correlates so strongly with past spend that
                        standard ML ignores the treatment signal
  3. Sleeping Dogs    – the program *hurts* low-frequency shoppers (negative CATE)

Ground-truth parameters:
  CATE(x)  = -40 + 15 * number_of_purchases
  ATE      ≈ +$35  (depends on Poisson draw)
  Naive    ≈ +$400 (selection bias inflates this by ~10×)
  DoWhy LR ≈ +$51  (biased upward by nonlinear confounders)
  DML      ≈ +$35  (flexible ML captures nonlinearities correctly)
  Outcome  = 1.1 * prev_spend + 2 * ses + 0.006 * prev_spend * ses
             - 0.04 * (ses-50)² + 2 * age + N(0,30) + CATE * T
"""

from pathlib import Path

import numpy as np
import pandas as pd


def generate_loyalty_data(
    n_customers: int = 10_000,
    random_seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)

    # ── 1. Demographics ──────────────────────────────────────────────
    age = rng.normal(45, 12, n_customers).clip(18, 80).astype(int)
    gender = rng.choice(
        ["M", "F", "Other"], size=n_customers, p=[0.48, 0.48, 0.04]
    )
    ses_index = rng.normal(50, 15, n_customers).clip(1, 100).round(1)

    # ── 2. Purchase history ──────────────────────────────────────────
    number_of_purchases = rng.poisson(4, n_customers) + 1
    spend_per_txn = 20 + 0.8 * ses_index + 0.3 * age + rng.normal(0, 10, n_customers)
    previous_spend_size = (number_of_purchases * spend_per_txn).clip(min=10).round(2)

    # ── 3. SELECTION BIAS (confounders → treatment) ──────────────────
    # Wealthy, heavy spenders are far more likely to join the loyalty program.
    # Strong coefficients ensure the naive estimate is inflated ~10× (≈$380).
    logit = -8.0 + 0.06 * ses_index + 0.008 * previous_spend_size
    prob_uptake = 1.0 / (1.0 + np.exp(-logit))
    loyalty_uptake = rng.binomial(1, prob_uptake)

    # ── 4. TRUE CATE (heterogeneous treatment effect) ────────────────
    # Annual fee of $40, but $15 cashback per purchase.
    # Low-frequency shoppers (≤2 purchases) lose money → "sleeping dogs".
    true_cate = -40 + 15 * number_of_purchases

    # ── 5. OUTCOME ───────────────────────────────────────────────────
    # Baseline future spend tracks previous spend closely (the regularization
    # trap: standard ML will latch onto previous_spend_size and ignore T).
    # Non-linear terms ensure DoWhy's linear regression misspecifies the
    # baseline, while DML's flexible ML models capture it correctly.
    noise = rng.normal(0, 30, n_customers)
    # Nonlinear baseline with confounder interactions that a linear
    # regression cannot capture.  The interaction between ses_index and
    # previous_spend_size is correlated with treatment selection (which
    # depends on both), so omitting it biases the linear ATE upward.
    # DML's flexible ML models capture this automatically.
    baseline_future_spend = (
        1.1 * previous_spend_size
        + 2.0 * ses_index
        + 0.006 * previous_spend_size * ses_index   # confounder interaction
        - 0.04 * (ses_index - 50) ** 2              # diminishing returns to SES
        + 2 * age
        + noise
    )
    future_spend = baseline_future_spend + true_cate * loyalty_uptake
    future_spend = future_spend.clip(min=0).round(2)

    df = pd.DataFrame(
        {
            "customer_id": np.arange(1, n_customers + 1),
            "age": age,
            "gender": gender,
            "ses_index": ses_index,
            "number_of_purchases": number_of_purchases,
            "previous_spend_size": previous_spend_size,
            "loyalty_uptake": loyalty_uptake,
            "future_spend": future_spend,
        }
    )
    return df


def main() -> None:
    df = generate_loyalty_data()

    out = Path("loyalty_program_data.csv")
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows → {out}")

    # ── quick sanity stats ───────────────────────────────────────────
    treated = df.query("loyalty_uptake == 1")["future_spend"]
    control = df.query("loyalty_uptake == 0")["future_spend"]
    naive_diff = treated.mean() - control.mean()

    n_purchases = df["number_of_purchases"]
    true_ate = (-40 + 15 * n_purchases).mean()

    print(f"\nNaive mean-difference  : ${naive_diff:>+.2f}  (inflated by selection bias)")
    print(f"True ATE (population)  : ${true_ate:>+.2f}")
    print(f"Sleeping-dog threshold : number_of_purchases ≤ 2  (CATE ≤ −$10)")
    print(f"\nTreatment uptake rate  : {df['loyalty_uptake'].mean():.1%}")
    print(f"Treated customers      : {df['loyalty_uptake'].sum():,}")


if __name__ == "__main__":
    main()

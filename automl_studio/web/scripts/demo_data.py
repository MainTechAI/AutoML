"""The synthetic table the hosted demo is recorded on: 3,000 made-up customers of a subscription service.

    python automl_studio/web/scripts/demo_data.py customer_churn.csv    # then record_demo.py customer_churn.csv churned

Deterministic (seed 0). It has what the demo should show the data checks finding: an ID column, a column with one
value, a column filled only after the outcome (a cancellation date: target leakage), dates, missing values and a
minority outcome (about 14% churn). Churn depends on the contract, tenure (most of all in the first six months), support
calls, fiber internet on a monthly contract, the payment method and high monthly charges, with noise, so a good model
is useful but far from perfect.
"""
import sys

import numpy as np
import pandas as pd

N = 3000
REFERENCE = pd.Timestamp("2024-11-30")  # the day the table was "exported"


def table(n: int = N, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
    tenure = np.clip(rng.gamma(2.0, 14.0, n).round().astype(int), 1, 72)
    internet = rng.choice(["Fiber", "DSL", None], n, p=[0.455, 0.40, 0.145])
    payment = rng.choice(["Bank transfer", "Electronic check", "Invoice", "Card"], n)
    calls = rng.poisson(1.4, n)
    charges = (rng.uniform(20, 110, n) + np.where(internet == "Fiber", 10, 0)).round(2)
    m2m, fiber = contract == "Month-to-month", internet == "Fiber"
    logit = (-3.4 + 1.1 * m2m - 0.6 * (contract == "Two year") - 0.02 * tenure + 1.2 * (tenure <= 6)
             + 0.35 * calls + 1.1 * (fiber & m2m) + 0.45 * (payment == "Electronic check")
             + 0.02 * np.maximum(charges - 80, 0) + rng.normal(0, 0.5, n))
    churned = rng.random(n) < 1 / (1 + np.exp(-logit))
    signup = REFERENCE - pd.to_timedelta(tenure * 30 + rng.integers(0, 30, n), unit="D")
    old = rng.random(n) < 0.04  # customers migrated from an old system all carry its import date
    signup = signup.where(~old, pd.Timestamp("2018-12-03"))
    charges_shown = np.where(rng.random(n) < 0.035, np.nan, charges)
    return pd.DataFrame({
        "customer_id": [f"CUST-{i:05d}" for i in range(n)],
        "tenure_months": tenure,
        "contract": contract,
        "internet": internet,
        "payment_method": payment,
        "support_calls": calls,
        "monthly_charges": charges_shown,
        "signup_date": signup.strftime("%Y-%m-%d"),
        "region": "Nordics",
        "cancellation_date": np.where(churned, "2024-11-15", None),
        "churned": np.where(churned, "yes", "no"),
    })


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "customer_churn.csv"
    df = table()
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} rows, churn {(df.churned == 'yes').mean():.1%}")

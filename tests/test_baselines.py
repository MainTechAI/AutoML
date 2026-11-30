"""The final model against random guessing, constant answers and simple models on the same test rows."""
import numpy as np
import pandas as pd

from automl_v2.baselines import baseline_predictions, compare


def _classes(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(dict(a=rng.normal(size=n), b=rng.normal(size=n), c=rng.choice(["x", "y"], n)))
    y = ((X.a * X.b > 0) ^ (X.c == "x")).astype(int).to_numpy()  # an interaction: a linear model can't see it
    return X, y


def test_classification_baselines_and_an_honest_comparison():
    X, y = _classes()
    tr, te = slice(0, 400), slice(400, None)
    b = baseline_predictions(X.iloc[tr], y[tr], X.iloc[te], "classification", ["no", "yes"])
    assert [r["id"] for r in b] == ["random", "majority", "linear", "tree"]
    assert all(r["pred"].shape == (200, 2) for r in b)
    perfect = np.eye(2)[y[te]]
    rows = {r["id"]: r for r in compare(perfect, y[te], b, "accuracy")}
    assert all(r["better"] and r["gain"] > 0 and r["ci"][0] > 0 for r in rows.values())
    assert 0.35 < rows["random"]["score"] < 0.65 and 0.45 < rows["linear"]["score"] < 0.65
    # the "model" is just the linear baseline: not better than itself, never "worse" either
    same = {r["id"]: r for r in compare(next(x["pred"] for x in b if x["id"] == "linear"), y[te], b, "roc_auc")}
    assert same["linear"]["gain"] == 0 and not same["linear"]["better"] and not same["linear"]["worse"]


def test_lower_is_better_metrics_report_a_positive_gain_for_a_better_model():
    X, y = _classes()
    b = baseline_predictions(X[:400], y[:400], X[400:], "classification")
    good = np.clip(np.eye(2)[y[400:]], 0.05, 0.95)
    rows = compare(good, y[400:], b, "log_loss")
    assert all(r["score"] > 0 for r in rows)  # log loss shown positive
    assert all(r["gain"] > 0 and r["better"] for r in rows)


def test_regression_baselines():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(dict(a=rng.normal(size=500), b=rng.choice(["p", "q", "r"], 500)))
    y = 3 * X.a.to_numpy() + np.where(X.b == "p", 5.0, 0.0) + rng.normal(scale=0.3, size=500)
    b = baseline_predictions(X[:400], y[:400], X[400:], "regression")
    assert [r["id"] for r in b] == ["random", "mean", "median", "linear", "tree"]
    rows = {r["id"]: r for r in compare(b[3]["pred"], y[400:], b, "rmse")}
    assert rows["mean"]["better"] and rows["random"]["better"] and rows["tree"]["better"]
    assert rows["mean"]["score"] > 2 and rows["mean"]["gain"] > 1.5  # RMSE in the target's units, shown positive
    worse = {r["id"]: r for r in compare(np.full((100, 1), 100.0), y[400:], b, "mae")}
    assert all(r["worse"] and r["gain"] < 0 for r in worse.values())

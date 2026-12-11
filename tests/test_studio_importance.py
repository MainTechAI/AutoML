"""Column importance is sized to its time limit: a slow final model gets fewer rounds and rows, not a long wait."""
import time

import numpy as np
import pandas as pd

from automl_studio import runner


class Model:
    """Predicts from column ``x`` alone; ``per_row`` seconds of work for every row it is given."""
    threshold_ = None
    classes_ = np.array(["0", "1"])

    def __init__(self, per_row=0.0):
        self.per_row, self.rows = per_row, 0

    def predict_matrix(self, X):
        self.rows += len(X)
        time.sleep(self.per_row * len(X))
        p = 1 / (1 + np.exp(-X["x"].to_numpy(dtype=float)))
        return np.column_stack([1 - p, p])


def _data(n=1000, noise=9):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=n), **{f"n{i}": rng.normal(size=n) for i in range(noise)}})
    return X, (X["x"] + rng.normal(scale=0.5, size=n) > 0).to_numpy(dtype=int)


def test_three_rounds_when_the_model_is_fast():
    X, y = _data()
    model = Model()
    imp = runner._importance(model, X, y, "roc_auc", 0, classes=["0", "1"])
    assert imp[0]["feature"] == "x" and imp[0]["importance"] > 0.2 and imp[0]["std"] is not None
    assert all(abs(d["importance"]) < 1e-9 for d in imp[1:])  # the model does not read the other columns
    assert model.rows == len(X) * (1 + 3 * X.shape[1])  # the test rows, then every column shuffled three times


def test_slow_model_gets_one_round_on_fewer_rows():
    X, y = _data()
    model = Model(per_row=2e-4)  # three rounds on every row: 6 s
    t = time.perf_counter()
    imp = runner._importance(model, X, y, "roc_auc", 0, classes=["0", "1"], max_seconds=1.0)
    assert time.perf_counter() - t < 4
    assert imp[0]["feature"] == "x" and imp[0]["std"] is None  # one round: no spread between rounds
    assert len(imp) == X.shape[1] and model.rows < len(X) * (1 + X.shape[1])

"""How much better than guessing? The final model against simple baselines on the same test rows.

A score means little on its own: 0.80 accuracy is impressive on balanced classes and useless when 80% of the rows
are one class. ``compare`` scores, on the test rows the model never saw:

* **random guessing**: classes drawn at random with the training frequencies; numbers drawn from the training values;
* **always the same answer**: the most common class (with the class frequencies as probabilities); for numbers the
  training mean, and the median (what MAE rewards);
* **a simple model**: logistic or ridge regression with default settings, and a decision tree of depth 3, on the
  same columns (numbers imputed and scaled, categories one-hot encoded), fitted on the training rows only.

Each baseline gets the model's gain over it with a 95% paired-bootstrap interval (the same resampled test rows for
both), so "better than guessing" is a statement with an error bar, not a hope.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .search import LOWER_IS_BETTER, REGRESSION_METRICS, score_matrix

N_BOOT = 1000


def _one_hot(labels: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((len(labels), n))
    out[np.arange(len(labels)), labels] = 1.0
    return out


def _simple_pipeline(model, X: pd.DataFrame):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="__missing__"),
                              OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, max_categories=32,
                                            sparse_output=False)), cat),
    ])
    return make_pipeline(prep, model)


def _prepare(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Numbers stored as text become numeric, everything else non-numeric becomes strings. Each column's type is
    decided on the training rows and applied to the test rows too: decided separately, a column of numbers with
    one stray string among the test rows would be numeric in training and text in the test."""
    from .preprocessing import category_labels, plain_numbers
    Xtr, Xte = plain_numbers(X_train).copy(), plain_numbers(X_test).copy()
    for c in Xtr.columns:
        s = Xtr[c]
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            numeric = bool(pd.to_numeric(s, errors="coerce").notna().sum() == s.notna().sum() and s.notna().any())
        elif pd.api.types.is_bool_dtype(s):
            numeric = False
        elif pd.api.types.is_numeric_dtype(s):
            numeric = True
        else:
            for X in (Xtr, Xte):  # pandas categoricals, of text or of numbers
                if c in X.columns:
                    X[c] = category_labels(X[c])
            continue
        for X in (Xtr, Xte):
            if c not in X.columns:
                continue
            if not numeric:
                X[c] = X[c].astype("object").where(X[c].notna(), "__missing__").astype(str)
            elif not pd.api.types.is_numeric_dtype(X[c]):
                X[c] = pd.to_numeric(X[c], errors="coerce")  # a test value that is not a number: missing (imputed)
    return Xtr, Xte


def baseline_predictions(X_train, y_train, X_test, task: str = "classification", classes=None,
                         random_state: int = 0) -> list[dict]:
    """Each baseline's prediction matrix on the test rows (probabilities, or one column of numbers).

    For classification ``y_train`` holds class indices 0..n-1 (``classes`` their names, in that order)."""
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    rng = np.random.default_rng(random_state)
    Xtr, Xte = _prepare(pd.DataFrame(X_train), pd.DataFrame(X_test))
    n = len(Xte)
    out = []
    if task == "regression":
        y = np.asarray(y_train, dtype=float)
        out.append(dict(id="random", name="Random guessing",
                        about="A training value drawn at random for each row.",
                        pred=rng.choice(y, size=n).reshape(-1, 1)))
        out.append(dict(id="mean", name="Always the average",
                        about=f"Predicts the training mean for every row.", pred=np.full((n, 1), y.mean())))
        out.append(dict(id="median", name="Always the median",
                        about="Predicts the training median for every row (the best constant for MAE).",
                        pred=np.full((n, 1), float(np.median(y)))))
        from sklearn.linear_model import Ridge
        simple = [("linear", "Simple linear model", "Ridge regression with default settings.", Ridge()),
                  ("tree", "Small decision tree", "A decision tree of depth 3: at most eight rules.",
                   DecisionTreeRegressor(max_depth=3, random_state=random_state))]
    else:
        y = np.asarray(y_train, dtype=int)
        k = int(max(y.max() + 1, len(classes) if classes is not None else 0))
        freq = np.bincount(y, minlength=k) / len(y)
        common = int(freq.argmax())
        name = f" (“{classes[common]}”)" if classes is not None else ""
        out.append(dict(id="random", name="Random guessing",
                        about="Each row gets a class drawn at random with the training frequencies.",
                        pred=_one_hot(rng.choice(k, size=n, p=freq), k)))
        prior = np.tile(freq, (n, 1))
        prior[:, common] += 1e-9  # ties: the most common class wins argmax
        out.append(dict(id="majority", name=f"Always the most common outcome{name}",
                        about="Predicts the most common training class for every row, with the class frequencies as "
                              "probabilities.", pred=prior))
        from sklearn.linear_model import LogisticRegression
        simple = [("linear", "Simple linear model", "Logistic regression with default settings.",
                   LogisticRegression(max_iter=2000)),
                  ("tree", "Small decision tree", "A decision tree of depth 3: at most eight rules.",
                   DecisionTreeClassifier(max_depth=3, random_state=random_state))]
    for bid, bname, about, model in simple:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe = _simple_pipeline(model, Xtr).fit(Xtr, y)
                if task == "regression":
                    pred = np.asarray(pipe.predict(Xte), dtype=float).reshape(-1, 1)
                else:
                    p = pipe.predict_proba(Xte)
                    pred = np.zeros((n, k))
                    pred[:, np.asarray(pipe.classes_, dtype=int)] = p
        except Exception:  # noqa: BLE001 - a baseline that cannot be fitted is simply not shown
            continue
        out.append(dict(id=bid, name=bname, about=about, pred=pred))
    return out


def compare(model_pred: np.ndarray, y_test, baselines: list[dict], metric: str, threshold: float | None = None,
            random_state: int = 0) -> list[dict]:
    """The model's test score against each baseline's, in display units (errors positive), with the model's gain
    and its 95% paired-bootstrap interval. ``gain`` > 0 always means the model is better."""
    y = np.asarray(y_test)
    sign = -1.0 if metric in LOWER_IS_BETTER else 1.0  # display units: lower-is-better metrics shown positive
    thr = threshold if metric not in ("roc_auc", "log_loss") and metric not in REGRESSION_METRICS else None

    def score(pred, idx=None, t=None):
        i = slice(None) if idx is None else idx
        return sign * score_matrix(metric, y[i], pred[i], t)

    mine = score(model_pred, t=thr)
    rows = []
    for b in baselines:
        try:
            base = score(b["pred"])
        except ValueError:
            continue
        if not np.isfinite(base):
            continue
        diffs = []
        rng = np.random.default_rng(random_state)  # the same resamples for every baseline, never all in memory
        for _ in range(N_BOOT):
            idx = rng.integers(0, len(y), len(y))
            try:
                d = sign * (score(model_pred, idx, thr) - score(b["pred"], idx))
            except ValueError:  # a resample without every class
                continue
            if np.isfinite(d):
                diffs.append(d)
        gain = sign * (mine - base)
        ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))] if len(diffs) >= N_BOOT // 2 else None
        rows.append(dict(id=b["id"], name=b["name"], about=b["about"], score=float(base), gain=float(gain), ci=ci,
                         better=bool(ci is not None and ci[0] > 0), worse=bool(ci is not None and ci[1] < 0)))
    return rows

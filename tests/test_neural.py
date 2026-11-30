"""PyTorch neural network families: every architecture trains, predicts and reloads; the search uses them; and
without PyTorch they are listed as unavailable instead of breaking anything."""
import io
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest

from automl_v2.spaces import default_registry, neural_families

warnings.filterwarnings("ignore")
NETS = ["torch_mlp", "resnet", "ft_transformer", "lstm", "gru", "cnn1d"]


def test_registry_lists_the_networks_and_skips_them_without_torch(monkeypatch):
    for task in ("classification", "regression"):
        fams = neural_families(task)
        assert list(fams) == NETS and all(not f.default and f.requires == "torch" for f in fams.values())
        assert set(NETS) <= set(default_registry(task, include_unavailable=True))
    import automl_v2.spaces as spaces
    real = spaces._has
    monkeypatch.setattr(spaces, "_has", lambda mod: False if mod == "torch" else real(mod))
    assert not set(NETS) & set(default_registry("classification"))
    from automl_studio import presets
    rows = {m["name"]: m for m in presets.available_models("regression")}
    assert rows["resnet"]["available"] is False and "automl-studio[torch]" in rows["resnet"]["needs"]
    assert rows["lightgbm"]["available"] is True


torch = pytest.importorskip("torch")
from automl_v2.neural import ARCHITECTURES, TorchClassifier, TorchRegressor  # noqa: E402


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    logit = 2 * X[:, 0] - X[:, 1] * X[:, 2]
    return X, (logit > 0).astype(int), logit + rng.normal(scale=0.2, size=n)


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_every_architecture_learns_and_reloads_on_cpu(arch):
    X, yc, yr = _data()
    c = TorchClassifier(arch=arch, device="cpu", max_epochs=40, max_seconds=20, random_state=0).fit(X[:240], yc[:240])
    p = c.predict_proba(X[240:])
    assert p.shape == (60, 2) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert (c.predict(X[240:]) == yc[240:]).mean() > 0.6  # better than a coin
    r = TorchRegressor(arch=arch, device="cpu", max_epochs=40, max_seconds=20, random_state=0).fit(X[:240], yr[:240])
    pred = r.predict(X[240:])
    assert pred.shape == (60,) and np.corrcoef(pred, yr[240:])[0, 1] > 0.3
    buf = io.BytesIO()
    joblib.dump(r, buf)
    buf.seek(0)
    back = joblib.load(buf)
    assert np.allclose(back.predict(X[240:]), pred, atol=1e-4) and back.device_.type == "cpu"


def test_extreme_inputs_are_clipped():
    X, _, yr = _data()
    r = TorchRegressor(arch="mlp", device="cpu", max_epochs=30, random_state=0).fit(X, yr)
    far = X[:1].copy()
    far[0, 0] = 600.0  # an outlier 600 standard deviations out predicts like one at the clip limit
    edge = X[:1].copy()
    edge[0, 0] = 5.0
    assert np.allclose(r.predict(far), r.predict(edge))


def test_the_search_uses_and_saves_the_networks(tmp_path):
    from automl_v2 import AutoMLClassifier, AutoMLRegressor
    X, yc, yr = _data(400)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)]).assign(c=np.where(X[:, 3] > 0, "a", "b"))
    m = AutoMLClassifier(time_budget=25, models=["torch_mlp", "resnet", "logreg"], n_jobs=2, n_parallel=1,
                         random_state=0).fit(df, yc)
    assert {"torch_mlp", "resnet"} & set(m.leaderboard_.model)
    back = joblib.load(m.save(tmp_path / "c.joblib"))
    assert np.allclose(back.predict_proba(df), m.predict_proba(df), atol=1e-4)
    r = AutoMLRegressor(time_budget=15, models=["torch_mlp"], stacking=False, n_jobs=2, n_parallel=1).fit(df, yr)
    assert r.predict(df).shape == (400,)

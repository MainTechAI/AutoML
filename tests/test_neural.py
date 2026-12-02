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


# ------------------------------------------------------------------ robustness (review of 2.4.0)
def test_early_stopping_rows_are_drawn_at_random_within_each_class():
    y = np.repeat([0, 1, 2], 100)  # a file sorted by class: the first rows of a class are not a sample of it
    splits = [TorchClassifier(random_state=s)._split(y, np.random.default_rng(s)) for s in (0, 1, 2)]
    for tr, va in splits:
        assert np.bincount(y[va]).tolist() == [10, 10, 10]  # still a tenth of every class
        assert not set(tr) & set(va) and len(tr) + len(va) == 300
    vals = [set(va.tolist()) for _, va in splits]
    assert vals[0] != vals[1] != vals[2] != vals[0]  # the seed decides, not the row order
    first = set(range(10)) | set(range(100, 110)) | set(range(200, 210))
    assert all(len(v & first) < 15 for v in vals)  # v2.4.0 took exactly these 30 rows for every seed


def test_fit_leaves_the_model_on_the_cpu_and_the_process_state_alone():
    import threading
    X, yc, yr = _data()
    before_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(3)
        torch.manual_seed(123)
        state = torch.get_rng_state()
        r = TorchRegressor(arch="resnet", device="cpu", max_epochs=5, n_jobs=1, random_state=0).fit(X, yr)
        pred = r.predict(X)
        assert torch.get_num_threads() == 3  # n_jobs applies to the fit and the prediction, not to the process
        assert torch.equal(torch.get_rng_state(), state)  # the seed is the fit's own, the process is not reseeded
        assert r.device_.type == "cpu" and all(p.device.type == "cpu" for p in r.model_.parameters())
        torch.rand(5)  # whatever the process drew in between, the same seed gives the same model
        again = TorchRegressor(arch="resnet", device="cpu", max_epochs=5, n_jobs=1, random_state=0).fit(X, yr)
        assert np.array_equal(again.predict(X), pred)

        # parallel CPU trials: the setting that comes back is the one from before all of them
        fits = [threading.Thread(target=lambda: TorchRegressor(device="cpu", max_epochs=3, n_jobs=1).fit(X, yr))
                for _ in range(3)]
        for t in fits:
            t.start()
        for t in fits:
            t.join()
        seen = []
        fresh = threading.Thread(target=lambda: seen.append(torch.get_num_threads()))
        fresh.start()
        fresh.join()
        assert torch.get_num_threads() == 3 and seen == [3]
    finally:
        torch.set_num_threads(before_threads)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_gpu_memory_is_released_after_every_fit():
    X, yc, yr = _data()
    torch.cuda.manual_seed(7)
    gpu_rng = torch.cuda.get_rng_state()
    kept = [TorchClassifier(arch="resnet", width=512, depth=6, device="cuda", max_epochs=3).fit(X, yc)]
    baseline = torch.cuda.memory_allocated()  # after one fit: the workspace CUDA allocates once is counted in
    for seed in range(1, 5):  # a search keeps its best models alive; each of these is ~50 MB of weights
        kept.append(TorchClassifier(arch="resnet", width=512, depth=6, device="cuda", max_epochs=3,
                                    random_state=seed).fit(X, yc))
    assert torch.cuda.memory_allocated() - baseline < 1e6
    assert torch.cuda.memory_reserved() - baseline < 64e6  # and the cache went back to the GPU
    assert torch.equal(torch.cuda.get_rng_state(), gpu_rng)
    for m in kept:  # prediction, and so the measured latency, is the CPU model's: the one a saved model loads as
        assert m.device_.type == "cpu" and all(p.device.type == "cpu" for p in m.model_.parameters())
    m = kept[0]
    assert (m.predict(X) == yc).mean() > 0.6
    buf = io.BytesIO()
    joblib.dump(m, buf)
    buf.seek(0)
    assert np.array_equal(joblib.load(buf).predict_proba(X), m.predict_proba(X))
    for arch in ("ft_transformer", "lstm"):  # cuDNN and attention weights predict on the CPU as well
        r = TorchRegressor(arch=arch, device="cuda", max_epochs=20, max_seconds=20).fit(X[:240], yr[:240])
        assert r.device_.type == "cpu" and np.corrcoef(r.predict(X[240:]), yr[240:])[0, 1] > 0.3


def test_class_weight_reaches_the_loss():
    from automl_v2.spaces import Context
    balanced = Context(n_rows=1000, n_features=1, n_classes=2, cat_mask=[False], class_weight="balanced")
    for name, spec in neural_families("classification").items():
        assert spec.build({}, balanced).class_weight == "balanced", name
    assert neural_families("regression")["resnet"].build({}, balanced).class_weight is None
    rng = np.random.default_rng(0)
    y = (np.arange(1000) % 20 == 0).astype(int)  # 5% positives that overlap the negatives
    X = (rng.normal(size=1000) + y).astype(np.float32).reshape(-1, 1)
    kw = dict(arch="mlp", width=32, device="cpu", max_epochs=40, dropout=0.0, random_state=0)
    plain = TorchClassifier(**kw).fit(X, y)
    weighted = TorchClassifier(class_weight="balanced", **kw).fit(X, y)
    assert plain.class_weight_ is None and np.allclose(weighted.class_weight_, [1000 / 1900, 10.0])
    assert (plain.predict(X) == 1).mean() < 0.05 < 0.2 < (weighted.predict(X) == 1).mean()
    labels = np.where(y == 1, "rare", "common")  # a dict is keyed by the labels, like scikit-learn's
    by_label = TorchClassifier(class_weight={"rare": 19.0}, **kw).fit(X, labels)
    assert np.allclose(by_label.class_weight_, [1.0, 19.0]) and (by_label.predict(X) == "rare").mean() > 0.2
    with pytest.raises(ValueError, match="classification"):
        TorchRegressor(class_weight="balanced", **kw).fit(X, y.astype(float))


def test_token_models_refuse_tables_that_are_wide_after_encoding():
    from sklearn.pipeline import make_pipeline
    from automl_v2.preprocessing import make_preprocessor
    from automl_v2.spaces import MAX_TOKENS, Context
    rng = np.random.default_rng(0)
    cats = [f"c{i}" for i in range(40)]  # 40 raw columns pass the registry's gate; one-hot makes 1,200 tokens
    df = pd.DataFrame(rng.integers(0, 30, size=(600, 40)).astype(str), columns=cats)
    y = rng.integers(0, 2, size=600)
    ctx = Context(n_rows=600, n_features=40, n_classes=2, cat_mask=[True] * 40)
    fams = neural_families("classification")
    assert make_preprocessor("dense", [], cats).fit_transform(df).shape[1] == 1200
    for name in ("ft_transformer", "lstm", "gru", "cnn1d"):
        assert fams[name].applicable(ctx) and fams[name].build({}, ctx).max_tokens == MAX_TOKENS
        with pytest.raises(ValueError, match="1200 columns after encoding"):
            make_pipeline(make_preprocessor("dense", [], cats), fams[name].build({}, ctx)).fit(df, y)
    wide = fams["torch_mlp"].build(dict(max_epochs=2, device="cpu"), ctx)  # no tokens, no limit
    assert wide.max_tokens is None and make_pipeline(make_preprocessor("dense", [], cats), wide).fit(df, y)
    X = rng.normal(size=(200, MAX_TOKENS)).astype(np.float32)  # at the limit it still trains
    TorchClassifier(arch="cnn", max_tokens=MAX_TOKENS, device="cpu", max_epochs=1).fit(X, y[:200])

    from automl_v2 import AutoMLClassifier  # in a search the refused family is a failed trial, not a failed search
    m = AutoMLClassifier(time_budget=12, models=["ft_transformer", "logreg"], stacking=False, n_jobs=2, n_parallel=1,
                         random_state=0).fit(df, y)
    assert set(m.leaderboard_.model) == {"logreg"}
    assert any("max_tokens" in t.user_attrs.get("error", "") for t in m.study_.trials)


@pytest.mark.parametrize("arch", ["mlp", "resnet"])
def test_a_fit_that_diverges_raises_instead_of_keeping_nan_weights(arch):
    X, yc, yr = _data()
    for model, y in ((TorchRegressor, yr), (TorchClassifier, yc)):
        with pytest.raises(ValueError, match="diverged"):  # v2.4.0 returned a model that predicts NaN
            model(arch=arch, device="cpu", lr=1e30, max_epochs=3).fit(X, y)


def test_no_rows_in_gives_no_rows_out_with_the_right_columns():
    X, yc, yr = _data()
    c = TorchClassifier(device="cpu", max_epochs=2).fit(X, np.arange(len(X)) % 3)
    assert c.predict_proba(X[:0]).shape == (0, 3) and c.predict(X[:0]).shape == (0,)
    r = TorchRegressor(device="cpu", max_epochs=2).fit(X, yr)
    assert r._raw(X[:0]).shape == (0, 1) and r.predict(X[:0]).shape == (0,)

"""Ready-made search plans, and validation of any plan (preset, edited, or proposed by an LLM)."""
from __future__ import annotations

import json
import math

from automl_v2.search import LABEL_METRICS, PROBA_METRICS, REGRESSION_METRICS
from automl_v2.spaces import Context, default_registry

METRICS = sorted(LABEL_METRICS | PROBA_METRICS)
METRICS_BY_TASK = {"classification": METRICS, "regression": sorted(REGRESSION_METRICS)}
IMBALANCE = [None, "class_weight", "threshold", "oversample", "undersample", "smote"]
TEXT_METHODS = ["tfidf", "embedding", "none"]
EMBEDDERS = ["fast", "balanced", "best"]
DEFAULT_TEXT = dict(method="tfidf", embedder="balanced", categories=True)
MODEL_INFO = {
    "lightgbm": "LightGBM gradient boosting",
    "catboost": "CatBoost gradient boosting",
    "xgboost": "XGBoost gradient boosting",
    "hist_gb": "scikit-learn histogram boosting",
    "random_forest": "Random forest",
    "extra_trees": "Extremely randomised trees",
    "logreg": "Logistic regression",
    "svm": "Support vector machine",
    "knn": "k-nearest neighbours",
    "mlp": "Neural network (MLP)",
    # extra families (off by default)
    "lda": "Linear discriminant analysis",
    "qda": "Quadratic discriminant analysis",
    "naive_bayes": "Gaussian naive Bayes",
    "decision_tree": "Decision tree",
    "adaboost": "AdaBoost",
    "bagging": "Bagged decision trees",
    "gaussian_process": "Gaussian process",
    "sgd": "Linear model (SGD)",
    "linear_svc": "Linear SVM",
    "ridge": "Ridge classifier",
    "nearest_centroid": "Nearest centroid",
    "dummy": "Baseline (class frequencies)",
    # neural networks in PyTorch (optional extra: automl-studio[torch]), CPU or GPU
    "torch_mlp": "Neural network (PyTorch MLP)",
    "resnet": "ResNet (PyTorch)",
    "ft_transformer": "FT-Transformer (PyTorch)",
    "lstm": "LSTM over columns (PyTorch)",
    "gru": "GRU over columns (PyTorch)",
    "cnn1d": "1-D CNN over columns (PyTorch)",
}
TORCH_HINT = ('Needs PyTorch: download it in Settings > Runtime, or pip install "automl-studio[torch]" '
              "(a GPU is used automatically when present)")
# regression: the same names where the family is the same, regression titles where they differ
MODEL_INFO_REGRESSION = dict(
    MODEL_INFO, ridge="Ridge regression", svm="Support vector regression", sgd="Linear model (SGD)",
    lasso="Lasso", elastic_net="Elastic net", huber="Huber regression (robust to outliers)",
    linear_svr="Linear SVR", dummy="Baseline (the mean)")
FAST_MODELS = ["lightgbm", "hist_gb", "logreg", "random_forest"]
COMPACT_MODELS = ["lightgbm", "hist_gb", "logreg"]
LINEAR = {"classification": "logreg", "regression": "ridge"}


def task_of(prof: dict | None) -> str:
    return "regression" if ((prof or {}).get("target") or {}).get("task") == "regression" else "classification"


def available_models(task: str = "classification") -> list[dict]:
    """Every family for the task; ``available`` is False when its optional library (e.g. PyTorch) is missing, and
    ``needs`` says how to install it."""
    info = MODEL_INFO_REGRESSION if task == "regression" else MODEL_INFO
    out = []
    for k, v in default_registry(task, include_unavailable=True).items():
        row = dict(name=k, title=info.get(k, k), default=v.default, available=v.installed())
        if not row["available"]:
            row["needs"] = TORCH_HINT if v.requires == "torch" else f"Needs the {v.requires} package"
        out.append(row)
    return out


def default_metric(prof: dict) -> str:
    tgt = prof.get("target") or {}
    if tgt.get("task") == "regression":
        return "rmse"
    if tgt.get("task") == "binary":
        return "roc_auc"
    return "balanced_accuracy" if tgt.get("minority_share", 1) < 0.05 else "log_loss"


def presets(prof: dict) -> list[dict]:
    metric = default_metric(prof)
    tgt = prof.get("target") or {}
    task = task_of(prof)
    imbalance = "class_weight" if task == "classification" and tgt.get("minority_share", 1) < 0.1 else None
    have = {m["name"] for m in available_models(task) if m["available"]}
    swap = lambda names: [LINEAR[task] if m == "logreg" else m for m in names]  # noqa: E731
    n = prof.get("n_rows", 0)
    plans = [
        dict(id="quick", title="Quick look", time_budget=60, models=[m for m in swap(FAST_MODELS) if m in have],
             summary="One minute with fast, reliable models. Good for a first answer."),
        dict(id="balanced", title="Balanced", time_budget=300, models=None,
             summary="Five minutes across every model family, then an ensemble of the best."),
        dict(id="thorough", title="Best quality", time_budget=1800, models=None,
             summary="Half an hour of search. Use when the extra accuracy matters."),
        dict(id="compact", title="Small and fast model", time_budget=300,
             models=[m for m in swap(COMPACT_MODELS) if m in have], max_model_bytes=2_000_000, max_predict_ms=50.0,
             summary="Keeps the saved model under 2 MB and one prediction under 50 ms, for apps and devices."),
    ]
    recommended = "quick" if n > 200_000 else "balanced"
    for p in plans:
        p.update(metric=metric, imbalance=imbalance, recommended=p["id"] == recommended, warm_start=[],
                 text=dict(DEFAULT_TEXT), task=task)
        p.setdefault("max_model_bytes", None)
        p.setdefault("max_predict_ms", None)
    return plans


def validate_plan(plan: dict, n_classes: int = 2, task: str = "classification") -> tuple[dict, list[str]]:
    """Return a clean plan and the list of things that were changed or dropped. Never executes plan text."""
    notes: list[str] = []
    reg = default_registry(task)
    out = dict(title=str(plan.get("title") or "Custom plan")[:80], task=task)
    try:
        budget = int(plan.get("time_budget", 300))
    except (TypeError, ValueError):
        budget, _ = 300, notes.append("time budget was not a number; using 300 s")
    out["time_budget"] = min(max(budget, 10), 24 * 3600)
    if out["time_budget"] != budget:
        notes.append(f"time budget clipped to {out['time_budget']} s")
    metric = plan.get("metric")
    fallback = "rmse" if task == "regression" else "roc_auc"
    if metric not in METRICS_BY_TASK[task] or (n_classes > 2 and metric == "f1"):
        notes.append(f"metric {metric!r} is not available for {task}; using {fallback}")
        metric = fallback
    out["metric"] = metric
    models = plan.get("models")
    if models:
        unknown = [m for m in models if m not in reg]
        if unknown:
            notes.append(f"unknown or uninstalled models dropped: {', '.join(map(str, unknown))}")
        models = [m for m in dict.fromkeys(models) if m in reg] or None
    out["models"] = models
    imb = plan.get("imbalance")
    if task == "regression" and imb:
        notes.append("rare-outcome strategies are for categories; removed")
        imb = None
    if imb not in IMBALANCE:
        notes.append(f"imbalance strategy {imb!r} is not available; using none")
        imb = None
    out["imbalance"] = imb
    for key, lo in (("max_model_bytes", 10_000), ("max_predict_ms", 0.1)):
        v = plan.get(key)
        if v in (None, "", 0):
            out[key] = None
            continue
        try:
            if not math.isfinite(float(v)):
                raise ValueError(v)
            out[key] = max(float(v), lo) if key == "max_predict_ms" else int(max(float(v), lo))
        except (TypeError, ValueError):
            out[key] = None
            notes.append(f"{key} was not a number; removed")
    ctx = Context(n_rows=1000, n_features=10, n_classes=0 if task == "regression" else max(2, n_classes),
                  cat_mask=[False] * 10, task=task)
    warm = []
    for cfg in plan.get("warm_start") or []:
        if not isinstance(cfg, dict):
            notes.append("a warm-start config that is not an object was dropped")
            continue
        name = cfg.get("model")
        params = cfg.get("params")
        if params is None and isinstance(cfg.get("params_json"), str):
            try:
                params = json.loads(cfg["params_json"])
            except ValueError:
                params = None
        if name not in reg or not isinstance(params, dict):
            notes.append(f"warm-start config for {name!r} dropped (unknown model or unreadable parameters)")
            continue
        params = {str(k): v for k, v in params.items() if isinstance(v, (int, float, str, bool)) or v is None}
        try:
            reg[name].build(params, ctx)  # constructing the estimator validates names and types
        except Exception as e:  # noqa: BLE001
            notes.append(f"warm-start config for {name} dropped: {type(e).__name__}: {str(e)[:120]}")
            continue
        if models and name not in models:
            notes.append(f"warm-start config for {name} dropped: {name} is not in the selected models")
            continue
        warm.append(dict(model=name, params=params))
    out["warm_start"] = warm[:10]
    out["text"] = validate_text(plan.get("text"), notes)
    return out, notes


def sends_texts_away(embedder) -> bool:
    """Would this embedding model send the texts to another computer? Only ``openai-compatible:<url>|<model>`` can
    name one. The app does not offer it, and nobody was asked whether the texts may leave."""
    from .llm import is_this_computer
    kind, _, rest = str(embedder or "").partition(":")
    return kind == "openai-compatible" and not is_this_computer(rest.split("|", 1)[0])


def validate_text(text, notes: list[str]) -> dict:
    """How free-text columns are used: method (tfidf, embedding, none), embedding model, and whether AI
    categories (if any were trained for this run) are added."""
    t = dict(DEFAULT_TEXT)
    if isinstance(text, dict):
        t.update({k: text[k] for k in ("method", "embedder", "categories") if k in text})
    if t["method"] not in TEXT_METHODS:
        notes.append(f"text method {t['method']!r} is not available; using tfidf")
        t["method"] = "tfidf"
    if t["method"] == "embedding":
        from automl_v2.text import embedder_available
        if not isinstance(t["embedder"], str) or not (t["embedder"] in EMBEDDERS or ":" in t["embedder"]):
            notes.append(f"embedding model {t['embedder']!r} is not known; using balanced")
            t["embedder"] = "balanced"
        if sends_texts_away(t["embedder"]):
            notes.append("an embedding server must be on this computer; using balanced")
            t["embedder"] = "balanced"
        try:
            ok, hint = embedder_available(t["embedder"])
        except ValueError:  # e.g. "foo:bar": the form of a spec, but no such kind of embedder
            notes.append(f"embedding model {t['embedder']!r} is not known; using balanced")
            t["embedder"] = "balanced"
            ok, hint = embedder_available(t["embedder"])
        if not ok:
            notes.append(f"text embeddings need an extra package ({hint}); using tfidf")
            t["method"] = "tfidf"
    t["categories"] = bool(t["categories"])
    return t

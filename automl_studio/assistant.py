"""AI features: problem review, search-plan proposal, and literature-grounded research reports.

The data stays on the user's computer. The LLM only ever sees a summary of the table (profiling.llm_view: column
names and types, missing and distinct counts, numeric summaries, the target's name and summary — class names and
counts, or a numeric range — and the checks; sample rows without the target and each column's most common values
only if the user opted in) and returns JSON that is validated here. Its suggestions are treated as hypotheses: plans
are checked against the model registry, fixes against the allowed actions, citations against the papers actually
retrieved.
"""
from __future__ import annotations

import json
from typing import Literal, Optional

from pydantic import BaseModel, Field

from . import literature, presets, profiling
from .llm import Provider, ask

Severity = Literal["info", "warning", "critical"]
FixAction = Literal["drop_column", "convert_datetime", "drop_rare_classes", "none"]
Metric = Literal["roc_auc", "log_loss", "accuracy", "balanced_accuracy", "f1", "f1_macro", "mcc", "rmse", "mae", "r2"]
Imbalance = Optional[Literal["class_weight", "threshold", "oversample", "undersample", "smote"]]

SYSTEM = ("You are a senior machine-learning engineer helping someone who does not write code build a "
          "model from a table: a classifier when the target is categories, a regression model when it is a "
          "number (the profile's target.task says which). Be concrete and plain-spoken; name columns. Only rely "
          "on the profile you are given; if something cannot be known from it, say so instead of guessing.")


def _metrics_note(prof: dict) -> str:
    task = presets.task_of(prof)
    return (f"Task: {task}. Allowed metrics for it: {presets.METRICS_BY_TASK[task]}"
            + (" (rmse and mae: lower is better, in the target's units; r2: share of variance explained)."
               if task == "regression" else "."))


# ----------------------------------------------------------------------------- review
class Fix(BaseModel):
    action: FixAction
    column: Optional[str] = Field(description="Column the fix applies to, or null")


class Risk(BaseModel):
    title: str = Field(description="Short headline in plain language")
    severity: Severity
    explanation: str = Field(description="Why this matters for the model, 1-3 sentences")
    evidence: str = Field(description="What in the profile shows this")
    fix: Fix


class Review(BaseModel):
    summary: str = Field(description="Two or three sentences: what is being predicted and how ready the data is")
    risks: list[Risk]
    metric: Metric = Field(description="Metric that best fits the goal and the target (class balance, or for a "
                                       "number whether large errors matter more: rmse, or typical ones: mae)")
    metric_reason: str
    questions: list[str] = Field(description="Questions whose answers would change the setup (e.g. timing of a column)")


def review(provider: Provider, df, target: str, goal: str = "", share_samples: bool = False,
           task: str | None = None) -> dict:
    prof = profiling.profile(df, target, task)
    view = profiling.llm_view(prof, df, share_samples)
    prompt = (f"Goal stated by the user: {goal or '(not given)'}\nTarget column: {target}\n{_metrics_note(prof)}\n\n"
              f"Data profile (JSON):\n{json.dumps(view, default=str)[:60000]}\n\n"
              "Review this problem before any model is trained. Confirm or dismiss each automatic check, add risks "
              "the checks missed (leakage, label definition, sampling, time ordering, fairness), and give a fix "
              "where one of the allowed actions applies. Otherwise use action 'none'.")
    out = ask(provider, SYSTEM, prompt, Review, effort="medium", log_name="review").model_dump()
    if out["metric"] not in presets.METRICS_BY_TASK[presets.task_of(prof)]:
        out["metric"] = presets.default_metric(prof)
    cols = set(df.columns)
    for r in out["risks"]:  # a fix may only touch columns that exist
        if r["fix"]["action"] != "none" and r["fix"]["column"] not in cols:
            r["fix"] = dict(action="none", column=None)
    return dict(review=out, profile_checks=prof["checks"])


# ----------------------------------------------------------------------------- plan
class WarmStart(BaseModel):
    model: str
    params_json: str = Field(description='Hyperparameters as a JSON object string, e.g. {"learning_rate": 0.05}')
    reason: str


class PlanOut(BaseModel):
    title: str
    rationale: str = Field(description="Why this plan fits this data, 2-4 sentences")
    time_budget: int = Field(description="Search time in seconds, 30-3600")
    metric: Metric
    models: list[str] = Field(description="Model families to search; empty list means all")
    imbalance: Imbalance
    max_model_bytes: Optional[int]
    max_predict_ms: Optional[float]
    warm_start: list[WarmStart] = Field(description="Up to 5 configurations worth evaluating first")
    fixes: list[Fix]
    risks: list[str]


def propose_plan(provider: Provider, df, target: str, goal: str = "", share_samples: bool = False,
                 constraints: dict | None = None, task: str | None = None) -> dict:
    prof = profiling.profile(df, target, task)
    task = presets.task_of(prof)
    models = [m for m in presets.available_models(task) if m["available"]]
    prompt = (f"Goal: {goal or '(not given)'}\nTarget: {target}\nConstraints from the user: "
              f"{json.dumps(constraints or {})}\n\nAvailable model families (use these exact names): "
              f"{json.dumps(models)}\n{_metrics_note(prof)}"
              + (" There are no classes, so imbalance must be null." if task == "regression" else "")
              + "\n\nData profile:\n"
              f"{json.dumps(profiling.llm_view(prof, df, share_samples), default=str)[:60000]}\n\n"
              "Propose an AutoML search plan. Pick model families that suit the data size and feature types, a "
              "time budget proportional to the data, the metric, an imbalance strategy if needed, size/latency "
              "limits only if the goal implies deployment constraints, and a few warm-start hyperparameter "
              "configurations you expect to be strong. Use the hyperparameter names the libraries use "
              "(e.g. learning_rate, num_leaves, n_estimators, max_depth, min_samples_leaf, C).")
    raw = ask(provider, SYSTEM, prompt, PlanOut, effort="high", log_name="plan").model_dump()
    n_classes = (prof.get("target") or {}).get("n_classes", 2)
    plan, notes = presets.validate_plan(dict(raw, models=raw["models"] or None), n_classes, task)
    cols = set(df.columns)
    fixes = [f for f in raw["fixes"] if f["action"] != "none" and f["column"] in cols]
    return dict(plan=dict(plan, title=raw["title"]), rationale=raw["rationale"], risks=raw["risks"], fixes=fixes,
                notes=notes)


# ----------------------------------------------------------------------------- research
class Finding(BaseModel):
    claim: str
    papers: list[str] = Field(description="ids of the provided papers that support the claim")
    strength: Literal["strong", "moderate", "weak"]


class Method(BaseModel):
    name: str
    why: str
    papers: list[str]
    available_here: bool = Field(description="True if it can be tested with the model families in this app")
    how_to_test: str


class Protocol(BaseModel):
    hypotheses: list[str] = Field(description="Falsifiable statements, decided before seeing results")
    baselines: list[str]
    validation: str = Field(description="Data splitting and repetition scheme")
    primary_metric: Metric
    statistical_test: str = Field(description="Test, correction for multiple comparisons, alpha")
    minimum_effect: str = Field(description="Smallest difference that would matter in practice")
    threats_to_validity: list[str]


class ResearchReport(BaseModel):
    question: str
    findings: list[Finding]
    methods: list[Method]
    protocol: Protocol
    gaps: list[str] = Field(description="What the retrieved literature does not answer")


def research(provider: Provider, question: str, prof: dict | None = None) -> dict:
    papers, failed = literature.search(question)
    ids = {p["id"] for p in papers}
    catalogue = [{k: p[k] for k in ("id", "title", "year", "venue", "citations", "abstract")} for p in papers]
    prompt = (f"Research question: {question}\n\n"
              + (f"Dataset profile:\n{json.dumps(profiling.llm_view(prof), default=str)[:20000]}\n\n" if prof else "")
              + f"Retrieved papers (cite only these ids):\n{json.dumps(catalogue)[:60000]}\n\n"
              "Synthesise what the literature says about this problem, which methods are worth testing, and write "
              "a pre-registered experiment protocol: hypotheses, baselines, repeated cross-validation with an "
              "untouched test set, a paired statistical test with multiple-comparison correction, and the minimum "
              "effect that matters. Mark weak evidence as weak. Do not cite anything that is not in the list.")
    rep = ask(provider, SYSTEM, prompt, ResearchReport, effort="high", log_name="research").model_dump()
    dropped = 0
    for item in rep["findings"] + rep["methods"]:
        kept = [p for p in item["papers"] if p in ids]
        dropped += len(item["papers"]) - len(kept)
        item["papers"] = kept
    return dict(report=rep, papers=papers, sources_failed=failed, citations_removed=dropped)

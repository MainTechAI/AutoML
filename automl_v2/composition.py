"""What the final model of a finished search is built from. Read-only; the result is plain JSON.

The final model is a blend (ensemble selection, automl_v2.ensemble): a weighted average of the predictions of some of
the search's candidates. A candidate is either a trial (one model with its settings) or a stacked model: a level-2
model fitted on the out-of-fold predictions of several trials (``AutoMLClassifier._stack``), which then reads those
trials' predictions at prediction time. So the final model uses the blend's members and, for every stacked member,
the trials it reads. Only those are listed; candidates that take part in nothing are left out.

    {"task", "metric", "kind": "single" (one trial, nothing to draw) or "ensemble",
     "score": the blend's cross-validated score in the metric's own terms,
     "final": [{"trial", "weight"}, ...]: the blend's members, largest weight first (weights sum to 1),
     "models": [{"trial", "source", "family", "config", "score", "weight", "stacked", "reads", "level2",
                 "with_columns"}, ...]}

``trial`` is the candidate's number (stacked models have negative numbers), ``score`` its cross-validated score in
the metric's own terms, ``weight`` its share of the blend (0 when it only feeds a stacked model). For a stacked model
``stacked`` is true, ``reads`` lists the trials it reads, ``level2`` names the level-2 model's family (``logreg``,
``ridge`` or ``lightgbm``) and ``with_columns`` says whether it also reads the table's own columns; for a trial these
are false, [], None and false.
"""
from __future__ import annotations

from .rashomon import _json, describe, display_score

# The level-2 model of each kind of stacked model (search.AutoMLClassifier._stack): its family, and whether it reads
# the table's columns besides the base models' predictions.
LEVEL2 = {"stack_logreg": ("logreg", False), "stack_ridge": ("ridge", False), "stack_lgbm": ("lightgbm", True)}


def composition(clf) -> dict:
    """``AutoMLClassifier.composition``: the blend's members and weights, and what each stacked member reads."""
    if not hasattr(clf, "ensemble_"):
        raise AttributeError("fit the search first: composition reads its final blend")
    every = list(clf.records_) + list(getattr(clf, "stack_records_", []))
    by_number = {r.number: r for r in every}
    members = sorted(((float(w), r) for w, r in clf.ensemble_ if w > 0), key=lambda m: (-m[0], -m[1].score))
    weights = {r.number: w for w, r in members}
    shown: dict[int, dict] = {}

    def add(r):
        if r.number in shown:
            return
        stacked = r.source == "stack"
        reads = [int(b) for b in (r.params.get("bases", []) if stacked else []) if b in by_number]
        level2, with_columns = LEVEL2.get(r.model, (None, False)) if stacked else (None, False)
        shown[r.number] = dict(trial=int(r.number), source=r.source, family=r.model, config=describe(r.params, r.source),
                               score=display_score(clf.metric, r.score), weight=weights.get(r.number, 0.0),
                               stacked=stacked, reads=reads, level2=level2, with_columns=with_columns)

    for _, r in members:
        add(r)
    for _, r in members:
        for b in shown[r.number]["reads"]:
            add(by_number[b])
    # trials before stacked models; within each, the blend's members by weight, then the rest best first (the
    # search's own scores are greater-is-better for every metric)
    models = sorted(shown.values(), key=lambda m: (m["stacked"], -m["weight"], -by_number[m["trial"]].score))
    single = len(members) == 1 and members[0][1].source != "stack"
    score = getattr(clf, "ensemble_oof_score_", None)
    return _json(dict(task=clf.task, metric=clf.metric, kind="single" if single else "ensemble",
                      score=None if score is None else display_score(clf.metric, score),
                      final=[dict(trial=int(r.number), weight=w) for w, r in members], models=models))

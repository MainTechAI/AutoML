"""AI categories for free-text columns, reviewed by a person.

1. **Propose** an editable two-level taxonomy (groups and subgroups) from a sample of distinct texts.
2. **Label** a sample of texts with that taxonomy, in small batches.
3. **Review**: the person corrects labels and edits the taxonomy in the UI.
4. **Distil**: a small local classifier (automl_v2.text.TextCategorizer) learns text -> subgroup from the
   reviewed labels and categorises every row, now and at prediction time. No LLM is called at prediction time.

The prediction target is never shown to the model: categories designed or assigned with the outcome in view
would leak it into the features. Texts leave the machine only for a non-local provider and only with the user's
explicit consent (``allow_remote``).
"""
from __future__ import annotations

import re
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, create_model

from . import storage
from .llm import LLMError, Provider, ask, on_this_computer

MAX_TEXT_CHARS = 400        # per text in a prompt
LABEL_BATCH = 40            # texts per labelling call
OTHER = ("Other", "Other")


class SubgroupOut(BaseModel):
    name: str = Field(description="Short name, 1-4 words")
    description: str = Field(description="One sentence: what belongs here")


class GroupOut(BaseModel):
    name: str = Field(description="Short name, 1-4 words")
    description: str = Field(description="One sentence: what belongs here")
    subgroups: list[SubgroupOut]


class TaxonomyOut(BaseModel):
    groups: list[GroupOut]
    notes: str = Field(description="Anything ambiguous about these texts, in one or two sentences")


SYSTEM_TAXONOMY = """You design category schemes for a free-text column of a table, so that a statistical model can use it.
Read the sample of texts and propose two levels of categories: broad groups, each with a few subgroups.
Rules:
- Categories describe what the texts are about (topic, request type, problem, sentiment where it matters), in plain words.
- Groups and subgroups must be mutually exclusive and together cover most texts; similar texts belong together.
- Use the language of the texts for names if it is not English.
- Do not create an "Other" group; one is added automatically.
- Do not guess personal information, and do not create categories about people's protected characteristics
  (health, ethnicity, religion, sexual orientation, political opinion) unless the texts are explicitly about them."""

SYSTEM_LABEL = """You assign each text to exactly one subgroup of a given category scheme.
Choose the subgroup whose description fits the text best. Use the "Other" subgroup only when nothing fits.
Answer for every numbered text."""


# ----------------------------------------------------------------------------- taxonomy helpers
def _clean(name: str, limit: int = 60) -> str:
    return re.sub(r"\s+", " ", str(name or "")).strip()[:limit] or "Unnamed"


def taxonomy_from_out(out: TaxonomyOut, max_groups: int, max_subgroups: int) -> dict:
    groups = []
    for gi, g in enumerate(out.groups[:max_groups], start=1):
        if _clean(g.name).lower() == "other":
            continue
        subs = [dict(id=f"g{gi}.s{si}", name=_clean(s.name), description=_clean(s.description, 200))
                for si, s in enumerate(g.subgroups[:max_subgroups], start=1)]
        if not subs:
            subs = [dict(id=f"g{gi}.s1", name=_clean(g.name), description=_clean(g.description, 200))]
        groups.append(dict(id=f"g{gi}", name=_clean(g.name), description=_clean(g.description, 200), subgroups=subs))
    groups.append(dict(id="other", name="Other", description="Texts that fit no other group",
                       subgroups=[dict(id="other.other", name="Other", description="Nothing else fits")]))
    return dict(groups=groups, notes=_clean(out.notes, 500))


def validate_taxonomy(tax: dict) -> dict:
    """Clean a taxonomy edited in the browser: names trimmed, ids unique, an Other subgroup always present."""
    groups, seen = [], set()
    for g in tax.get("groups") or []:
        gid = str(g.get("id") or f"g{len(groups) + 1}")[:40]
        subs = []
        for s in g.get("subgroups") or []:
            sid = str(s.get("id") or f"{gid}.s{len(subs) + 1}")[:60]
            if sid in seen:
                continue
            seen.add(sid)
            subs.append(dict(id=sid, name=_clean(s.get("name")), description=_clean(s.get("description", ""), 200)))
        if subs:
            groups.append(dict(id=gid, name=_clean(g.get("name")), description=_clean(g.get("description", ""), 200),
                               subgroups=subs))
    if "other.other" not in seen:
        groups.append(dict(id="other", name="Other", description="Texts that fit no other group",
                           subgroups=[dict(id="other.other", name="Other", description="Nothing else fits")]))
    if len(seen | {"other.other"}) < 2:
        raise ValueError("the taxonomy needs at least one subgroup besides Other")
    return dict(groups=groups, notes=str(tax.get("notes") or "")[:500])


def subgroup_index(tax: dict) -> dict[str, tuple[str, str]]:
    return {s["id"]: (g["name"], s["name"]) for g in tax["groups"] for s in g["subgroups"]}


# ----------------------------------------------------------------------------- the LLM steps
def check_privacy(provider: Provider, allow_remote: bool, share_samples: bool = False) -> None:
    """Texts leave this computer only when the user confirmed it for this column. The "sample rows" setting is not
    that confirmation (it covers five rows for the assistant, this sends hundreds of texts), and neither is the
    provider's name: Ollama or LM Studio on another machine is another machine."""
    if on_this_computer(provider) or allow_remote:
        return
    raise LLMError(f"This sends sample texts from your data to {provider.title}. Confirm it in the dialog, "
                   "or use a model on this computer (Ollama or LM Studio at a localhost address).")


def sample_texts(df: pd.DataFrame, column: str, n: int, seed: int = 0) -> list[str]:
    if column not in df.columns:
        raise ValueError(f"no column named {column!r}")
    s = df[column].dropna().astype(str).str.strip()
    s = s[s != ""].drop_duplicates()
    return s.sample(min(n, len(s)), random_state=seed).tolist()


def _numbered(texts: list[str]) -> str:
    return "\n".join(f"{i}. {t[:MAX_TEXT_CHARS].replace(chr(10), ' ')}" for i, t in enumerate(texts, start=1))


def propose(provider: Provider, column: str, texts: list[str], max_groups: int = 8, max_subgroups: int = 6,
            instructions: str = "") -> dict:
    prompt = (f"Column: {column!r}. {len(texts)} distinct texts, sampled at random:\n\n{_numbered(texts)}\n\n"
              f"Propose at most {max_groups} groups with at most {max_subgroups} subgroups each.")
    if instructions.strip():
        prompt += f"\nThe user adds: {instructions.strip()[:1000]}"
    out = ask(provider, SYSTEM_TAXONOMY, prompt, TaxonomyOut, max_tokens=6000, effort="medium",
              log_name="text_taxonomy")
    return taxonomy_from_out(out, max_groups, max_subgroups)


def label(provider: Provider, tax: dict, texts: list[str]) -> list[str]:
    """Subgroup id for each text (one call per LABEL_BATCH texts)."""
    tax = validate_taxonomy(tax)
    ids = [s["id"] for g in tax["groups"] for s in g["subgroups"]]
    item = create_model("LabelItem", i=(int, ...), subgroup=(Literal[tuple(ids)], ...))
    out_model = create_model("Labels", labels=(list[item], ...))
    scheme = "\n".join(f"- {s['id']}: {g['name']} / {s['name']}: {s['description']}"
                       for g in tax["groups"] for s in g["subgroups"])
    result: list[str] = []
    for start in range(0, len(texts), LABEL_BATCH):
        chunk = texts[start:start + LABEL_BATCH]
        prompt = (f"Category scheme (subgroup id: group / subgroup: description):\n{scheme}\n\n"
                  f"Texts:\n{_numbered(chunk)}\n\nReturn one label per text, with i = the text's number.")
        out = ask(provider, SYSTEM_LABEL, prompt, out_model, max_tokens=60 * len(chunk) + 500, effort="low",
                  log_name="text_labels")
        by_i = {lab.i: lab.subgroup for lab in out.labels}
        result += [by_i.get(i, "other.other") for i in range(1, len(chunk) + 1)]
    return result


# ----------------------------------------------------------------------------- distillation and storage
def _cv_predictions(texts: list[str], y: np.ndarray, tax_index: dict, method: str, embedder) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold predictions of the local classifier on the labelled texts (how well it reproduces them)."""
    from sklearn.model_selection import KFold, StratifiedKFold
    from automl_v2.text import TextCategorizer
    counts = pd.Series(y).value_counts()
    k = int(min(5, max(2, counts.min()))) if counts.min() >= 2 else 5
    splitter = StratifiedKFold(k, shuffle=True, random_state=0) if counts.min() >= k else KFold(k, shuffle=True, random_state=0)
    pred = np.empty(len(y), dtype=object)
    conf = np.zeros(len(y))
    t = pd.Series(texts)
    for tr, va in splitter.split(t, y if isinstance(splitter, StratifiedKFold) else None):
        m = TextCategorizer("text", tax_index, method=method, embedder=embedder).fit(t.iloc[tr], y[tr])
        pred[va], conf[va] = m.predict(t.iloc[va])
    return pred, conf


def train(df: pd.DataFrame, column: str, tax: dict, labels: list[dict], method: str = "tfidf",
          embedder=None) -> dict:
    """labels: [{text, subgroup_id, source: "ai" | "person"}]. Saves the categorizer; returns its summary."""
    from automl_v2.text import TextCategorizer
    tax = validate_taxonomy(tax)
    index = subgroup_index(tax)
    rows = [(str(lab["text"]), str(lab["subgroup_id"])) for lab in labels
            if lab.get("text") and lab.get("subgroup_id") in index]
    if len(rows) < 20:
        raise ValueError("Label at least 20 texts before training the categories.")
    texts, y = [r[0] for r in rows], np.asarray([r[1] for r in rows], dtype=object)
    if len(set(y)) < 2:
        raise ValueError("All labelled texts are in one subgroup; label more varied texts or edit the categories.")
    pred, conf = _cv_predictions(texts, y, index, method, embedder)
    group_of = {sid: g for sid, (g, _) in index.items()}
    agreement = dict(subgroup=float(np.mean(pred == y)),
                     group=float(np.mean([group_of[a] == group_of[b] for a, b in zip(pred, y)])), n=len(y))
    prefix, n = column, 2
    while any(str(c).startswith((f"{prefix}_group", f"{prefix}_subgroup", f"{prefix}_category_confidence"))
              for c in df.columns):  # the new columns must not replace one of the table
        prefix, n = f"{column}_{n}", n + 1
    model = TextCategorizer(column, index, method=method, embedder=embedder, prefix=prefix).fit(texts, y)
    full = model.transform(df[[column]])
    model_id = storage.new_id("textcat")
    folder = storage.home() / "text_models" / model_id
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "model.joblib")
    summary = dict(
        id=model_id, column=column, method=method, embedder=embedder, taxonomy=tax, agreement=agreement,
        n_labels=len(y), n_person=sum(1 for lab in labels if lab.get("source") == "person"),
        groups=full[model.output_columns[0]].value_counts(dropna=False).rename_axis("name").reset_index(name="rows")
        .assign(name=lambda d: d["name"].fillna("(empty)")).to_dict("records"),
        output_columns=model.output_columns)
    review = [dict(text=t, label=yy, predicted=p, confidence=float(c))
              for t, yy, p, c in zip(texts, y, pred, conf)]
    storage.write_json(folder / "meta.json", summary)
    storage.write_json(folder / "labels.json", dict(labels=labels))
    return dict(summary, review=sorted(review, key=lambda r: (r["label"] == r["predicted"], r["confidence"])))


def load(model_id: str):
    path = storage.home() / "text_models" / storage.safe_id(model_id) / "model.joblib"
    if not path.exists():
        raise ValueError(f"no text categories {model_id!r}")
    return joblib.load(path)


def meta(model_id: str) -> dict | None:
    return storage.read_json(storage.home() / "text_models" / storage.safe_id(model_id) / "meta.json")


def preview(df: pd.DataFrame, model_id: str, n: int = 200) -> list[dict]:
    """Rows of the whole table with their categories, least confident first: what to review next."""
    model = load(model_id)
    col = model.column
    s = df[col].dropna().astype(str)
    s = s[s.str.strip() != ""].drop_duplicates().head(20000)
    sub, conf = model.predict(s)
    order = np.argsort(conf)[:n]
    return [dict(text=s.iloc[i][:MAX_TEXT_CHARS], predicted=sub[i], confidence=float(conf[i])) for i in order]

"""Build the catalogue of known scientific datasets that AutoML Studio offers (automl_studio/catalog.json).

    python benchmarks/build_studio_catalog.py          # needs the network (OpenML), ~2 minutes

Datasets: the OpenML-CC18 suite (study 99), the AutoML Benchmark classification tasks this repository was
benchmarked on (results/), and a few classics. For each: name, target, size, licence, a short description and
popularity from OpenML, and, for the benchmark tasks, our published test scores at the 5-minute budget
(automl_v2, the best of the 14 systems, AutoGluon), so a user can compare a run in the app with the benchmark.
Sorted by popularity: the number of runs (experiments) the OpenML community has uploaded for the dataset.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import httpx

HERE = Path(__file__).parent
OUT = HERE.parent / "automl_studio" / "catalog.json"
API = "https://www.openml.org/api/v1/json"
ES = "https://www.openml.org/es/data/data"
CLASSICS = [61, 40945, 187, 24, 53, 1510]  # iris, titanic, wine, mushroom, heart-statlog, wdbc
BUDGET = 300

client = httpx.Client(timeout=60, follow_redirects=True, headers={"User-Agent": "automl-studio-catalog-builder"})


def get(url: str) -> dict:
    for attempt in range(4):
        try:
            r = client.get(url)
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def benchmark_scores() -> dict[int, dict]:
    """Per AMLB task at the 5-minute budget: mean test score per system (ROC AUC binary, log loss multiclass)."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(HERE / "current_results.py"), str(Path(tmp) / "cur")], check=True,
                       stdout=subprocess.DEVNULL)
        per = defaultdict(lambda: defaultdict(list))
        meta = {}
        for f in (Path(tmp) / "cur" / "results" / f"b{BUDGET}").glob("*/*.json"):
            r = json.loads(f.read_text())
            if r.get("status") != "ok" or not r.get("test"):
                continue
            metric = "roc_auc" if r["n_classes"] == 2 else "log_loss"
            per[r["task"]][r["system"]].append(r["test"][metric])
            meta[r["task"]] = dict(metric=metric, dataset=r["dataset"])
    out = {}
    for task, systems in per.items():
        metric = meta[task]["metric"]
        means = {s: sum(v) / len(v) for s, v in systems.items()}
        pick = min if metric == "log_loss" else max
        best = pick(means, key=means.get)
        out[task] = dict(metric=metric, budget_s=BUDGET, systems=len(means),
                         automl_v2=round(means["automl_v2"], 4) if "automl_v2" in means else None,
                         autogluon=round(means["autogluon"], 4) if "autogluon" in means else None,
                         best_system=best, best=round(means[best], 4))
    return out


def summary(text: str) -> str:
    """The first plain sentence or two of an OpenML description (they start with author and source lines)."""
    lines = []
    for line in (text or "").splitlines():
        s = line.strip()
        if not s or re.match(r"^(\*\*|#|!\[|\||-{3,}|Author|Source|Please cite|Citation)", s, re.I):
            if lines:
                break
            continue
        lines.append(s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", " ".join(lines))   # markdown links
    s = re.sub(r"[*_`]+", "", s).strip()
    if len(s) > 260:
        s = s[:257].rsplit(" ", 1)[0] + "…"
    return s


def main():
    print("benchmark scores…", flush=True)
    bench = benchmark_scores()
    amlb_tasks = sorted(bench)
    print(f"  {len(amlb_tasks)} tasks", flush=True)
    cc18 = get(f"{API}/study/99")["study"]["data"]["data_id"]
    targets, suites, task_of = {}, defaultdict(set), {}
    for did in map(int, cc18):
        suites[did].add("OpenML-CC18")
    for tid in amlb_tasks:
        t = get(f"{API}/task/{tid}")["task"]
        src = next(i for i in t["input"] if i["name"] == "source_data")["data_set"]
        did = int(src["data_set_id"])
        targets[did] = src["target_feature"]
        suites[did].add("AutoML Benchmark")
        task_of[did] = tid
    for did in CLASSICS:
        suites[did].add("Classic")
    entries = []
    for i, did in enumerate(sorted(suites)):
        d = get(f"{API}/data/{did}")["data_set_description"]
        es = get(f"{ES}/{did}")["_source"]
        q = es.get("qualities") or {}  # {"NumberOfInstances": 150.0, ...}
        n_classes = int(float(q.get("NumberOfClasses") or 0))
        target = targets.get(did) or d.get("default_target_attribute")
        if n_classes < 2 or not target or "," in str(target) or not d.get("parquet_url"):
            print(f"  skip {did} {d.get('name')}: classes={n_classes} target={target}", flush=True)
            continue
        ignore = d.get("ignore_attribute") or []
        ignore = [ignore] if isinstance(ignore, str) else list(ignore)
        if d.get("row_id_attribute"):
            ignore.append(d["row_id_attribute"])
        e = dict(id=did, name=d["name"], version=int(d.get("version") or 1), target=target, ignore=ignore,
                 rows=int(float(q.get("NumberOfInstances") or 0)), features=int(float(q.get("NumberOfFeatures") or 1)) - 1,
                 classes=n_classes, missing=int(float(q.get("NumberOfMissingValues") or 0)),
                 suites=sorted(suites[did]), runs=int(es.get("runs") or 0),
                 downloads=int(es.get("total_downloads") or es.get("nr_of_downloads") or 0),
                 licence=d.get("licence") or "", summary=summary(d.get("description", "")),
                 url=f"https://www.openml.org/d/{did}", parquet_url=d["parquet_url"])
        if did in task_of and task_of[did] in bench:
            e["benchmark"] = dict(task=task_of[did], **bench[task_of[did]])
        entries.append(e)
        if i % 10 == 0:
            print(f"  {i + 1}/{len(suites)} {e['name']}", flush=True)
    entries.sort(key=lambda e: (-e["runs"], e["name"].lower()))
    OUT.write_text(json.dumps(dict(
        built=time.strftime("%Y-%m-%d"), source="OpenML (openml.org); scores: benchmarks/results",
        popularity="runs uploaded to OpenML for the dataset", datasets=entries), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(entries)} datasets)")


if __name__ == "__main__":
    main()

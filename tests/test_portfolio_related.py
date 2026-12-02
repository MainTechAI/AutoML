"""The learned portfolio and the benchmark: the training datasets that are benchmark data under another name."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
P = ROOT / "benchmarks" / "portfolio"


def _build():
    spec = importlib.util.spec_from_file_location("portfolio_build", P / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_related_datasets_are_training_datasets():
    related = json.loads((P / "related.json").read_text())
    names = {d["did"]: d["name"] for d in json.loads((P / "datasets.json").read_text())}
    assert len(related) == 7 and all(names.get(r["did"]) == r["name"] for r in related)
    assert all(r["benchmark_task"] and r["relation"] for r in related)
    assert _build().related_dids() == {r["did"] for r in related}


def test_the_shipped_portfolio_is_the_selection_from_the_committed_results():
    build = _build()
    configs = json.loads((P / "configs.json").read_text())
    results = [json.loads(p.read_text()) for p in sorted((P / "results").glob("*.json"))]
    shipped = [p["id"] for p in json.loads((ROOT / "automl_v2" / "portfolio.json").read_text())["portfolio"]]
    M, _ = build.matrix(results, configs)
    chosen = build.anytime_order(M, build.greedy(M, len(shipped)), build.relative_cost(results, configs))
    assert [configs[j]["id"] for j in chosen] == shipped
    # selected without the related datasets, most of it is the same (benchmarks/portfolio/sensitivity.py)
    clean = [r for r in results if int(r["did"]) not in build.related_dids()]
    M, _ = build.matrix(clean, configs)
    assert len(clean) == len(results) - 7
    assert len({configs[j]["id"] for j in build.greedy(M, len(shipped))} & set(shipped)) >= 18

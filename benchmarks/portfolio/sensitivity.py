"""Did the training datasets related to benchmark tasks (related.json) shape the portfolio or its benchmark result?

    python benchmarks/portfolio/sensitivity.py

Seven of the 100 training datasets are the same data as five benchmark tasks under another name. This prints:

1. the selection without them, next to the selection without seven other datasets drawn at random (200 draws):
   how much of the shipped portfolio survives in each case;
2. the benchmark comparison of the learned portfolio with library defaults (results/amlb_roihu_v2_variants.tgz,
   both with stacking), on all tasks and without the five related ones, computed as benchmarks/aggregate.py does.
"""
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import aggregate  # noqa: E402
import build  # noqa: E402

K, DRAWS = 25, 200


def selection():
    configs = json.loads((HERE / "configs.json").read_text())
    results = [json.loads(p.read_text()) for p in sorted((HERE / "results").glob("*.json"))]
    related = build.related_dids()

    def select(res):
        M, _ = build.matrix(res, configs)
        return [configs[j]["id"] for j in build.greedy(M, K)], M

    shipped = [p["id"] for p in json.loads((HERE.parents[1] / "automl_v2" / "portfolio.json").read_text())["portfolio"]]
    assert set(select(results)[0]) == set(shipped), "the shipped portfolio is not what build.py selects from results/"
    clean = [r for r in results if int(r["did"]) not in related]
    ids, M = select(clean)
    col = {c["id"]: j for j, c in enumerate(configs)}
    print(f"Selection without the {len(results) - len(clean)} related datasets ({len(clean)} left): "
          f"{len(set(ids) & set(shipped))} of {K} configurations are the shipped ones")
    print(f"  mean best normalised score on those {len(clean)} datasets: shipped portfolio "
          f"{M[:, [col[i] for i in shipped]].max(axis=1).mean():.4f}, re-selected {M[:, [col[i] for i in ids]].max(axis=1).mean():.4f}")
    rng = np.random.default_rng(0)
    shared = []
    for _ in range(DRAWS):  # the same number of unrelated datasets left out instead
        out = set(rng.choice(len(clean), len(results) - len(clean), replace=False).tolist())
        rest = [r for i, r in enumerate(clean) if i not in out] + [r for r in results if int(r["did"]) in related]
        shared.append(len(set(select(rest)[0]) & set(shipped)))
    print(f"Selection without {len(results) - len(clean)} unrelated datasets drawn at random ({DRAWS} draws): median "
          f"{np.median(shared):.0f} of {K} are the shipped ones (5th to 95th percentile {np.percentile(shared, 5):.0f} "
          f"to {np.percentile(shared, 95):.0f})")


def benchmark():
    tasks = {r["benchmark_task"] for r in json.loads((HERE / "related.json").read_text())}
    rows = []
    with tarfile.open(HERE.parent / "results" / "amlb_roihu_v2_variants.tgz") as t:
        for m in t.getmembers():
            parts = Path(m.name).parts
            variant = next((p for p in parts if p in ("results_v2pf2", "results_v2s")), None)
            if variant is None or not m.name.endswith(".json"):
                continue
            r = json.load(io.TextIOWrapper(t.extractfile(m), encoding="utf-8"))
            test, const = r.get("test") or {}, r.get("constant") or {}
            rows.append(dict(budget=r["budget"], system="portfolio" if variant == "results_v2pf2" else "defaults",
                             task=r["task"], fold=r["fold"], dataset=r.get("dataset"), metric=r.get("metric"),
                             status=r.get("status"),
                             score=test.get(r.get("metric")) if r.get("status") == "ok" else np.nan,
                             constant=const.get(r.get("metric")), accuracy=test.get("accuracy"),
                             fit_seconds=r.get("fit_seconds"), size_bytes=r.get("size_bytes"),
                             latency_ms=r.get("latency_ms"), n_train=r.get("n_train")))
    df = pd.DataFrame(rows)
    names = aggregate.fill_task_meta(df).groupby("task").dataset.first()
    related = set(names[names.isin(tasks)].index)
    assert len(related) == len(tasks), f"not every related task is in the results: {sorted(tasks - set(names))}"
    print("\nLearned portfolio (anytime order) against library defaults, both with stacking: tasks won / tied / lost "
          "and the two-sided Wilcoxon p on normalised scores")
    for budget, g in df.groupby("budget"):
        for label, part in (("all tasks", g), (f"without the {len(related)} related tasks", g[~g.task.isin(related)]),
                            (f"the {len(related)} related tasks", g[g.task.isin(related)])):
            table, per_task, _ = aggregate.summarise(part, "defaults", n_boot=10)
            row = table[table.system == "portfolio"].iloc[0]
            wide = per_task.pivot(index="task", columns="system", values="norm")
            print(f"  {budget:>5} s, {label:28s} {int(row.tasks):2d} tasks: {row.wins_vs_ref}, p = {row.wilcoxon_p_vs_ref:.3f}, "
                  f"mean difference in normalised score {float((wide.portfolio - wide.defaults).mean()):+.4f}")


if __name__ == "__main__":
    selection()
    benchmark()

"""Pick OpenML classification datasets for learning the portfolio, excluding the AMLB benchmark suite.

    python benchmarks/portfolio/select_datasets.py [--max 100]

A benchmark dataset is excluded by id and by name. The same data also exists on OpenML under other names (another
feature set of the same rows, another label, a recoded or a synthetic copy): those known are listed in related.json
and excluded too. datasets.json was written before that list existed and still holds them, see README.md.
"""
import argparse
import json
import re
from pathlib import Path

import openml
import pandas as pd

HERE = Path(__file__).parent
SOURCE_SUITES = [99, 14, 218]          # OpenML-CC18, OpenML100, AutoML Benchmark (2019): curated, varied datasets
EXCLUDE_SUITE = 271                    # AMLB classification: the held-out test


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=100)
    ap.add_argument("--min-rows", type=int, default=300)
    ap.add_argument("--max-rows", type=int, default=100_000)
    ap.add_argument("--max-features", type=int, default=500)
    ap.add_argument("--max-classes", type=int, default=20)
    args = ap.parse_args()

    test = openml.tasks.list_tasks(task_id=openml.study.get_suite(EXCLUDE_SUITE).tasks, output_format="dataframe")
    test_dids, test_names = set(test.did.astype(int)), {norm(n) for n in test.name}

    dids = set()
    for sid in SOURCE_SUITES:
        try:
            suite = openml.study.get_suite(sid)
            dids |= set(openml.tasks.list_tasks(task_id=suite.tasks, output_format="dataframe").did.astype(int))
        except Exception as e:  # noqa: BLE001
            print(f"suite {sid}: {e}")
    meta = Path(HERE.parents[1], "meta_learning", "util", "did_tid.pkl")
    if meta.exists():  # the meta-learning study's datasets are also a good, varied pool
        dids |= {int(d) for d in pd.read_pickle(meta)}
    ds = openml.datasets.list_datasets(data_id=sorted(dids), output_format="dataframe")
    ok = ds[(ds.status == "active") & ds.NumberOfInstances.between(args.min_rows, args.max_rows)
            & (ds.NumberOfFeatures <= args.max_features) & ds.NumberOfClasses.between(2, args.max_classes)]
    ok = ok[~ok.did.astype(int).isin(test_dids) & ~ok.name.map(norm).isin(test_names)]
    related = {int(r["did"]) for r in json.loads((HERE / "related.json").read_text())}
    ok = ok[~ok.did.astype(int).isin(related)]  # a benchmark dataset under another name
    ok = ok.assign(key=ok.name.map(norm)).sort_values("version").drop_duplicates("key")  # one version per name
    ok = ok.sample(frac=1.0, random_state=0).head(args.max)
    out = [dict(did=int(r.did), name=r.name, rows=int(r.NumberOfInstances), features=int(r.NumberOfFeatures),
                classes=int(r.NumberOfClasses)) for r in ok.itertuples()]
    (HERE / "datasets.json").write_text(json.dumps(out, indent=1))
    print(f"{len(out)} datasets (excluded {len(test_dids)} AMLB datasets by id and name, and {len(related)} "
          "datasets related to them)")


if __name__ == "__main__":
    main()

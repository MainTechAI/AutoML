"""Write the job list for a benchmark campaign (one line: system task fold budget).

    python benchmarks/make_jobs.py --budget 300 --folds 3 --systems automl_v2 autogluon flaml > jobs_300.txt

Tasks: OpenML suite 271 (AMLB classification), filtered by size so a run fits 8 cores / 16 GB.
"""
import argparse

import openml

ap = argparse.ArgumentParser()
ap.add_argument("--budget", type=int, required=True)
ap.add_argument("--folds", type=int, default=3)
ap.add_argument("--systems", nargs="+", default=[])
ap.add_argument("--max-rows", type=int, default=110_000)
ap.add_argument("--max-features", type=int, default=2_000)
ap.add_argument("--max-classes", type=int, default=100)
ap.add_argument("--list-tasks", action="store_true", help="print the selected tasks instead")
args = ap.parse_args()

suite = openml.study.get_suite(271)
t = openml.tasks.list_tasks(task_id=suite.tasks, output_format="dataframe")
t = t[(t.NumberOfInstances <= args.max_rows) & (t.NumberOfFeatures <= args.max_features)
      & (t.NumberOfClasses <= args.max_classes)].sort_values("NumberOfInstances", ascending=False)
if args.list_tasks:
    print(t[["tid", "did", "name", "NumberOfInstances", "NumberOfFeatures", "NumberOfClasses"]].to_string(index=False))
else:
    for tid in t.tid:  # largest first, so the long runs start early
        for fold in range(args.folds):
            for system in args.systems:
                print(system, int(tid), fold, args.budget)

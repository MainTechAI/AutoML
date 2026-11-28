"""Download the OpenML evaluations (study 1 tasks) that the meta-learning parsers read.

Usage:
    python meta_learning/etl_scripts/download_evaluations.py [--all-flows] [--workers 4]

By default only the evaluations of the estimator flows the EvalParser*.py modules use
(SVC, RandomForest, AdaBoost, MLP) are downloaded; this takes well under an hour instead
of the ~1 day needed for every flow. The script is resumable: tasks that already have a
file are skipped. Files go to AUTOML_META_RESULTS, or meta_learning/parameters_results_study1.
An OpenML API key is optional (set OPENML_APIKEY).
"""
import argparse
import os
import re
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import openml
import pandas as pd

warnings.simplefilter(action='ignore', category=FutureWarning)

META_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.environ.get('AUTOML_META_RESULTS', os.path.join(META_DIR, 'parameters_results_study1'))
PAGE = 1000  # largest page the OpenML server accepts
PARSED_ESTIMATORS = r'^sklearn\.(svm\._?classes\.SVC|ensemble\._?forest\.RandomForestClassifier|' \
                    r'ensemble\._?weight_boosting\.AdaBoostClassifier|' \
                    r'neural_network\._?multilayer_perceptron\.MLPClassifier)$'


def parsed_flow_ids():
    flows = pd.read_pickle(os.path.join(META_DIR, 'util', 'df_sklearn_flows.pkl'))
    return sorted(int(i) for i in flows.loc[flows.name.str.match(PARSED_ESTIMATORS), 'id'])


def download_task(did, tid, flows):
    out = Path(RESULTS_DIR) / str(did) / (str(tid) + '.pkl')
    if out.exists():
        return did, tid, 'skipped'
    kwargs = dict(function='predictive_accuracy', tasks=[tid], sort_order='desc', output_format='dataframe')
    if flows:
        kwargs['flows'] = flows
    # The server rejects pages over 1000 rows ("Requested result limit too high"), while
    # openml-python asks for 10000 by default, so page explicitly.
    pages = []
    while True:
        page = openml.evaluations.list_evaluations_setups(offset=PAGE * len(pages), size=PAGE, **kwargs)
        pages.append(page)
        if len(page) < PAGE:
            break
    evals = pd.concat(pages, ignore_index=True)
    if evals.empty:
        return did, tid, 'empty'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    evals.to_pickle(tmp)
    os.replace(tmp, out)  # never leave a partial file that would be skipped next time
    return did, tid, len(evals)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--all-flows', action='store_true', help='download every flow, as the original script did')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    openml.config.apikey = os.environ.get('OPENML_APIKEY', '')
    openml.config.retry_policy = 'robot'
    openml.config.connection_n_retries = 50

    did_tid = pd.read_pickle(os.path.join(META_DIR, 'util', 'did_tid.pkl'))
    flows = None if args.all_flows else parsed_flow_ids()
    jobs = [(did, tid) for did, tids in did_tid.items() for tid in tids]
    print(f'{len(jobs)} tasks, {"all" if flows is None else len(flows)} flows -> {RESULTS_DIR}', flush=True)
    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(download_task, did, tid, flows): (did, tid) for did, tid in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                did, tid, status = fut.result()
                print(f'[{i}/{len(jobs)}] did={did} tid={tid}: {status}', flush=True)
            except Exception as e:  # keep going; a rerun retries only the missing tasks
                failed.append(futures[fut])
                print(f'[{i}/{len(jobs)}] did={futures[fut][0]} tid={futures[fut][1]}: FAILED {e!r}', flush=True)
    print(f'done, {len(failed)} failed' + (' (rerun to retry them)' if failed else ''), flush=True)


if __name__ == '__main__':
    main()

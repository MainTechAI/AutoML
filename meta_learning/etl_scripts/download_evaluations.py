# The script downloads all evaluations_setups for task_ids from study1
# The runtime was about one day
import openml
import pandas as pd
from pathlib import Path
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

openml.config.apikey = ''  # insert your apikey
openml.config.retry_policy = 'robot'
openml.config.connection_n_retries = 150

import os
META_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.environ.get('AUTOML_META_RESULTS', os.path.join(META_DIR, 'parameters_results_study1'))

did_tid = pd.read_pickle(os.path.join(META_DIR, 'util', 'did_tid.pkl'))


for did, tid_list in did_tid.items():
    print('did['+str(did)+']')
    for tid in tid_list:
        print('  tid['+str(tid)+']')
        fpath = os.path.join(RESULTS_DIR, str(did))

        evals = openml.evaluations.list_evaluations_setups(
            function='predictive_accuracy',
            tasks=[tid],
            sort_order = 'desc',output_format = 'dataframe')

        if evals.empty == False:
            Path(fpath).mkdir(parents=True, exist_ok=True)
            evals.to_pickle(os.path.join(fpath, str(tid) + '.pkl'))
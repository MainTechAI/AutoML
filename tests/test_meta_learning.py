"""Tests for the meta-learning helpers (run: python -m pytest -q tests)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from meta_learning.util import utils  # noqa: E402
from meta_learning import EvalParserSVM  # noqa: E402


def test_training_table_is_not_empty():
    train, test = utils.load_metafeature_table('train'), utils.load_metafeature_table('test')
    assert train.shape[0] > 400 and test.shape[0] > 0  # the committed df_dids_for_train.pkl had 0 rows
    assert not set(train.Dataset_ID) & set(test.Dataset_ID)


def test_nearest_dataset_of_a_training_row_is_itself():
    train = utils.load_metafeature_table('train')
    for i in np.random.RandomState(0).choice(len(train), 20, replace=False):
        row = train.iloc[i]
        assert utils.get_nearest_dids(row.drop('Dataset_ID').to_numpy())[0] == int(row.Dataset_ID)


def test_all_training_datasets_are_returned_once():
    train = utils.load_metafeature_table('train')
    dids = utils.get_nearest_dids(utils.load_metafeature_table('test').iloc[0].drop('Dataset_ID').to_numpy())
    assert sorted(dids) == sorted(int(d) for d in train.Dataset_ID)


def test_series_input_is_aligned_by_name_and_inf_is_handled():
    train = utils.load_metafeature_table('train')
    row = train.iloc[3].drop('Dataset_ID')
    shuffled = row.sample(frac=1, random_state=0)
    assert utils.get_nearest_dids(shuffled)[0] == int(train.iloc[3].Dataset_ID)
    row_inf = row.copy()
    row_inf.iloc[:5] = np.inf
    assert len(utils.get_nearest_dids(row_inf)) == len(train)


def test_large_magnitude_columns_do_not_dominate():
    # A KDTree on raw values matched datasets on the few columns with huge ranges only
    train = utils.load_metafeature_table('train').drop(columns='Dataset_ID').to_numpy(dtype=float)
    z, _ = utils._standardize(train, train[0])
    var = z.var(axis=0)
    assert var.max() / var.sum() < 0.2


def test_missing_evaluations_give_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(utils, 'RESULTS_DIR', str(tmp_path / 'missing'))
    with pytest.raises(FileNotFoundError, match='download_evaluations'):
        utils.evaluations_dir(1)


def test_svm_hyperparameters_from_evaluations(monkeypatch, tmp_path):
    flow_id = int(pd.read_pickle(utils.SKLEARN_FLOWS_PKL).query("name == 'sklearn.svm.classes.SVC'").id.iloc[0])
    (tmp_path / '11').mkdir()
    evals = pd.DataFrame({
        'flow_id': [flow_id, flow_id],
        'flow_name': ['sklearn.svm.classes.SVC(1)'] * 2,
        'function': ['predictive_accuracy'] * 2,
        'value': [0.9, 0.8],
        'parameters': [{'sklearn.svm.classes.SVC(1)_kernel': '"rbf"', 'sklearn.svm.classes.SVC(1)_gamma': '0.1',
                        'sklearn.svm.classes.SVC(1)_C': '10.0', 'sklearn.svm.classes.SVC(1)_degree': '3'},
                       {'sklearn.svm.classes.SVC(1)_kernel': '"linear"', 'sklearn.svm.classes.SVC(1)_gamma': '"auto"',
                        'sklearn.svm.classes.SVC(1)_C': '1.0', 'sklearn.svm.classes.SVC(1)_degree': '3'}],
    })
    evals.to_pickle(tmp_path / '11' / '59.pkl')
    monkeypatch.setattr(utils, 'RESULTS_DIR', str(tmp_path))
    hps = EvalParserSVM.get_optimal_hyperparameters_svm([11], n=2, verbose=False)
    assert list(hps.kernel) == ['rbf', 'linear'] and list(hps.value) == [0.9, 0.8]


def test_neighbours_without_openml_runs_are_skipped(monkeypatch, tmp_path):
    # 134 of the 493 training datasets have no runs of these four flows; a neighbour among them crashed
    (tmp_path / '11').mkdir()
    monkeypatch.setattr(utils, 'RESULTS_DIR', str(tmp_path))
    assert EvalParserSVM.get_optimal_hyperparameters_svm([12, 13], n=1, verbose=False).empty

import os

import numpy as np
import pandas as pd
from scipy import spatial

# All paths are relative to the meta_learning package, so the code runs from any clone location.
META_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METAFEATURES_CSV = os.path.join(META_DIR, 'datasets_metafeatures', 'study1_metafeatures.csv')
DID_TID_PKL = os.path.join(META_DIR, 'util', 'did_tid.pkl')
SKLEARN_FLOWS_PKL = os.path.join(META_DIR, 'util', 'df_sklearn_flows.pkl')
# OpenML evaluations downloaded by etl_scripts/download_evaluations.py (not stored in git).
# Set AUTOML_META_RESULTS to use another location.
RESULTS_DIR = os.environ.get('AUTOML_META_RESULTS', os.path.join(META_DIR, 'parameters_results_study1'))


def evaluations_dir(did):
    path = os.path.join(RESULTS_DIR, str(did))
    if not os.path.isdir(RESULTS_DIR):
        raise FileNotFoundError(
            'OpenML evaluation results not found at %s. Run meta_learning/etl_scripts/download_evaluations.py '
            'or set the AUTOML_META_RESULTS environment variable to the folder that holds them.' % RESULTS_DIR)
    return path


def load_metafeature_table(split='train'):
    """
    Meta-features of the OpenML-CC18/study-1 datasets.

    split='train' - datasets that have OpenML tasks (and therefore evaluations) in util/did_tid.pkl
    split='test'  - the remaining datasets
    split='all'   - everything

    Built from study1_metafeatures.csv. The committed df_dids_for_train.pkl is empty (0 rows) because it was
    generated on a machine where the evaluation results were not present, so it is no longer used.
    """
    table = pd.read_csv(METAFEATURES_CSV)
    if split == 'all':
        return table
    with_tasks = set(int(d) for d in pd.read_pickle(DID_TID_PKL).keys())
    mask = table['Dataset_ID'].astype(int).isin(with_tasks)
    if split == 'train':
        return table[mask].reset_index(drop=True)
    if split == 'test':
        return table[~mask].reset_index(drop=True)
    raise ValueError("split must be 'train', 'test' or 'all'")


def extract_meta_features(ds_X, ds_Y, categorical_cols):
    from pymfe.mfe import MFE  # optional dependency, only needed here

    # define meta-features that you want to compute
    model = MFE(groups="all", random_state=42, measure_time='total_summ')
    allowed_features = set(model.valid_metafeatures())
    excluded_features = ['pb', 'cls_coef', 'density', 'hubs', 'lsc', 'n1', 'n2', 'n3', 'n4', 't1',
                         'conceptvar', 'cohesiveness', 'impconceptvar', 'wg_dist', 'vdu',
                         'l1', 'l2', 'l3', 'two_itemset', 'f1v']
    excluded_features = set(excluded_features)
    allowed_features = allowed_features - excluded_features

    ds_X = pd.DataFrame(ds_X).copy()
    ds_X['RESULT_LABEL_COLUMN5184_Y'] = np.asarray(ds_Y)

    # drop duplicate values
    ds_X = ds_X.drop_duplicates()

    # Convert nan to category "?", 0 for the rest
    cat_cols = ds_X.select_dtypes(include='category').columns.tolist()
    for cat_name in cat_cols:
        new_cat = "?"
        if new_cat not in ds_X[cat_name].cat.categories.tolist():
            ds_X[cat_name] = ds_X[cat_name].cat.add_categories(new_cat)
        ds_X[cat_name] = ds_X[cat_name].fillna(new_cat)
    ds_X = ds_X.fillna(0)

    # sample data
    eff_num_samples = ds_X.shape[1] * 10
    if eff_num_samples < ds_X.shape[0]:
        ds_X = ds_X.sample(n=eff_num_samples, random_state=42, replace=False)
    if 1000 < ds_X.shape[0]:
        ds_X = ds_X.sample(n=1000, random_state=42, replace=False)

    # preprocessing
    Y = ds_X['RESULT_LABEL_COLUMN5184_Y'].values.tolist()
    ds_X = ds_X.drop('RESULT_LABEL_COLUMN5184_Y', axis=1)
    X = ds_X.values.tolist()

    # extract metafeatures
    model = MFE(groups="all", features=allowed_features, random_state=42)
    model = model.fit(X, Y, cat_cols=categorical_cols, precomp_groups=[], suppress_warnings=True, verbose=0)
    res = model.extract(suppress_warnings=True, verbose=1, out_type=pd.DataFrame)

    # a Series keyed by meta-feature name, so get_nearest_dids can align it with the stored table
    return res.iloc[0]


def _standardize(train, query):
    """
    Robust scaling of the meta-features, fitted on the training table.

    The raw meta-features span many orders of magnitude (3 of 132 columns carried ~100% of the
    variance, and some rows contain inf), so a KDTree on raw values effectively matched datasets on
    those 3 columns only. Here inf -> NaN -> column median, then (x - median) / IQR, clipped.
    """
    train = np.where(np.isfinite(train), train, np.nan)
    query = np.where(np.isfinite(query), query, np.nan)
    median = np.nanmedian(train, axis=0)
    median = np.where(np.isnan(median), 0.0, median)
    q75, q25 = np.nanpercentile(train, [75, 25], axis=0)
    scale = np.where(np.isnan(q75 - q25) | (q75 - q25 <= 0), 1.0, q75 - q25)
    train = np.where(np.isnan(train), median, train)
    query = np.where(np.isnan(query), median, query)
    z_train = np.clip((train - median) / scale, -10, 10)
    z_query = np.clip((query - median) / scale, -10, 10)
    keep = z_train.std(axis=0) > 0  # constant columns carry no information
    return z_train[:, keep], z_query[..., keep]


def get_nearest_dids(metafeatures, table=None):
    """
    Returns the dataset ids of the training datasets, ordered from the most to the least similar.

    metafeatures: pandas Series keyed by meta-feature name (as returned by extract_meta_features), or a
    1D sequence in the column order of study1_metafeatures.csv (without Dataset_ID).
    """
    if table is None:
        table = load_metafeature_table('train')
    if table.shape[0] == 0:
        raise ValueError('The meta-feature training table is empty')
    X_train = table.drop('Dataset_ID', axis=1).to_numpy(dtype=float)
    if isinstance(metafeatures, pd.Series):  # align by name; missing meta-features become NaN -> median
        metafeatures = metafeatures.reindex(table.columns.drop('Dataset_ID'))
    query = np.asarray(metafeatures, dtype=float).reshape(-1)
    if query.shape[0] != X_train.shape[1]:
        raise ValueError('Expected %d meta-features, got %d' % (X_train.shape[1], query.shape[0]))

    X_train, query = _standardize(X_train, query)
    kd_tree = spatial.KDTree(X_train)
    _, order = kd_tree.query(query, k=X_train.shape[0])
    order = np.atleast_1d(order)
    return [int(d) for d in table['Dataset_ID'].to_numpy()[order]]


def clear_strings_in_dict(parsed):
    for key,val in parsed.items():
        if isinstance(val, str):
            parsed[key] = parsed[key].replace('\"', '').replace('\'', '')
            if val.lower() == 'true':
                parsed[key] = 'True'
            if val.lower() == 'false':
                parsed[key] = 'False'
            parsed[key] = " ".join(parsed[key].split())

    return parsed

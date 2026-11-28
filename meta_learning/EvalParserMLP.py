import numpy as np
import pandas as pd
from os import listdir
from os.path import isfile, join
import os
from .util.utils import (get_nearest_dids, clear_strings_in_dict, evaluations_dir,
                         load_metafeature_table, SKLEARN_FLOWS_PKL)
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)


def get_optimal_hyperparameters_mlp(closest_dids, n=1, p_type='automl', verbose=True):
    # the function obtains the best hyperparameters according to the most similar datasets
    # the most relevant results will be obtained for
    df_results = pd.DataFrame()
    for dataset_id in closest_dids:
        df_res_did = get_parameters_by_did_mlp(dataset_id, n=n, p_type=p_type)
        if df_res_did.shape[0] != 0:
            df_results = pd.concat([df_results, df_res_did], ignore_index=True)
            df_results = df_results.drop_duplicates(subset=df_results.columns.difference(['function','value']))
        if df_results.shape[0] >= n:
            break
        if verbose == True:
            print(f'dataset[id='+str(dataset_id)+'] processed, '+str(df_results.shape[0])+'/'+str(n)+' runs obtained')
    return df_results.iloc[:n]


def get_parameters_by_did_mlp(did, n=1, p_type='automl'):
    # n: int(0>n) or str('all') - number of results returned. By default, only single best result is returned.
    # p_type: str = 'automl' return only parameters relevant to the AutoML app (small subset)
    #         str = 'all' return default parameters (the whole set), use in case if there is not enough results
    #
    # returns parameters of the best evaluations from OpenML
    #         when there is no such results, returns False

    res_path = evaluations_dir(did)
    if not os.path.isdir(res_path):  # no OpenML runs of these flows on this dataset
        return pd.DataFrame()

    pkls = [f for f in listdir(res_path) if isfile(join(res_path, f))]
    tids = [int(f.replace('.pkl','')) for f in pkls]

    df_results = pd.DataFrame()
    for tid in tids:
        # combine results from all task_ids
        df_res_tid = get_params_mlp(did, tid, n, p_type)
        if df_res_tid.shape[0] != 0:
            df_results = pd.concat([df_results, df_res_tid], ignore_index=True)
            df_results = df_results.drop_duplicates(subset=df_results.columns.difference(['function','value']))

    # get only n best results
    if df_results.shape[0] != 0:
        df_results.sort_values(by='value', ascending=False, inplace=True)

    results = df_results.iloc[:n]
    return results


# The most important function I guess
def get_params_mlp(did, tid, num_results, p_type='automl'):
    # Load all evaluations for a given task_id
    fpath = os.path.join(evaluations_dir(did), str(tid) + '.pkl')
    df = pd.read_pickle(fpath)

    # Filter out other packages (Weka, R, etc)
    FLOW_IDS_ALLOWED = pd.read_pickle(SKLEARN_FLOWS_PKL).id.to_list()
    df = df.loc[df['flow_id'].isin(FLOW_IDS_ALLOWED)].reset_index(drop=True)

    # 1. Strict search for RandomForest algorithm (without Pipeline, VotingClassifier, etc)
    df_randomforest = df[
        df['flow_name'].str.contains('^sklearn.neural_network.multilayer_perceptron.MLPClassifier',regex=True,case=False) |
        df['flow_name'].str.contains('^sklearn.neural_network._multilayer_perceptron.MLPClassifier',regex=True,case=False)
    ]  # TODO I didn't properly tested this but the second condition should be useful
    df_randomforest.reset_index(drop=True)
    num_rows = df_randomforest.shape[0]

    df_params = pd.DataFrame()
    if num_rows != 0:
        for metric,value,param_dict in df_randomforest[["function", "value", "parameters"]].values:
            # I don't need duplicated parameters, iterate until rows != num_results
            if p_type == 'automl':
                parsed = parse_mlp(param_dict)
            elif p_type == 'all':
                parsed = parse_mlp_all(param_dict)
            #TODO not sure about this thing
            if type(parsed) == bool:
                #print('False',param_dict)
                continue
            parsed['function'] = metric
            parsed['value'] = value
            df_params = pd.concat([df_params, pd.DataFrame([parsed])], ignore_index=True)
            df_params = df_params.drop_duplicates(subset=df_params.columns.difference(['function','value']))
            if df_params.shape[0] == num_results:
                break

    # you can implement less strict rules in case if df_params.shape[0] < num_results
    # ...
    return df_params


def parse_mlp(param_dict):
    hp_my = ['hidden_layer_sizes', 'activation', 'solver', 'learning_rate', 'learning_rate_init', 'max_iter']
    all_hp_dict = {}
    for hp in hp_my:
        hp_dict = {hp:val for key, val in param_dict.items() if key.endswith(hp)}
        if hp_dict:
            all_hp_dict = {**all_hp_dict, **hp_dict}
        else:
            return False
    return clear_strings_in_dict(all_hp_dict)


def parse_mlp_all(param_dict):
    # Attention
    # The parameters are inconsistent across all OpenML evals.
    # You need to handle missing keys
    hp_default = ["hidden_layer_sizes", "activation","solver", "alpha","batch_size","learning_rate",
                  "learning_rate_init", "power_t", "max_iter","shuffle", "tol","momentum",
                    "nesterovs_momentum", "early_stopping","validation_fraction", "beta_1", "beta_2",
                    "epsilon", "n_iter_no_change", "max_fun"]
    all_hp_dict = {}
    for hp in hp_default:
        hp_dict = {hp:val for key, val in param_dict.items() if key.endswith(hp)}
        if hp_dict:
            all_hp_dict = {**all_hp_dict, **hp_dict}
        #else:
        #    return False
    return clear_strings_in_dict(all_hp_dict)


if __name__ == "__main__":
    # Test data (20 samples from OpenML)
    datasets_qualities_test = load_metafeature_table('test')
    X_test = datasets_qualities_test.drop('Dataset_ID', axis=1).values
    metafeatures = X_test[3]

    n = 10
    p_type = 'automl'  # options 'automl, 'all'
    closest_dids = get_nearest_dids(metafeatures)

    df_hps = get_optimal_hyperparameters_mlp(closest_dids, n, p_type)
    print(df_hps.to_string())

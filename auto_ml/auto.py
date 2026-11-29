import ast
import io
import os
import re
import warnings
from time import perf_counter

import hyperopt
import joblib
import numpy as np
import pandas as pd
from hyperopt import tpe, hp, fmin, STATUS_OK, STATUS_FAIL, Trials
from sklearn import neural_network, ensemble, svm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, FunctionTransformer, LabelEncoder
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

from models import ModelHolder
from utility import hyperopt_compat  # noqa: F401  (NumPy >= 2.5 fix, must precede fmin)
from utility.util import split_val_score, cross_val_score, LabelDecodingClassifier, to_float, to_str

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action="ignore", category=ConvergenceWarning)

RESULT_COLUMNS = ['accuracy', 'model', 'model_name', 'model_memory', 'prediction_time_ms', 'train_time']

# Names that may appear in hyperparameter strings stored in the OpenML evaluations
_NAMED_VALUES = {'null': None, 'None': None, 'True': True, 'False': False, 'nan': np.nan,
                 'DecisionTreeClassifier': DecisionTreeClassifier, 'ExtraTreeClassifier': ExtraTreeClassifier}


def _literal(node):
    if isinstance(node, ast.Name):  # bare identifiers such as rbf, gini, auto
        return _NAMED_VALUES.get(node.id, node.id)
    if isinstance(node, (ast.Tuple, ast.List)):
        values = [_literal(e) for e in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _NAMED_VALUES:
        cls = _NAMED_VALUES[node.func.id]
        return cls(**{kw.arg: _literal(kw.value) for kw in node.keywords})
    return ast.literal_eval(node)


def parse_hyperparameter(text):
    """Safely turns a hyperparameter string from the OpenML results into a Python value.

    Replaces ``eval``: only literals, bare identifiers (returned as strings) and calls to the
    tree classes listed in ``_NAMED_VALUES`` are accepted.
    """
    if not isinstance(text, str):
        return text
    text = text.strip()
    if text in _NAMED_VALUES:
        return _NAMED_VALUES[text]
    return _literal(ast.parse(text, mode='eval').body)


def _add_repo_root_to_path():
    import sys
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.append(repo_root)


def meta_learned_configs(closest_dids, used_algorithms, n=1, verbose=True):
    """[name, estimator class, params] of the best OpenML configurations on the given datasets.

    closest_dids    - OpenML dataset ids, most similar first (see meta_learning.util.utils.get_nearest_dids)
    used_algorithms - {'AdaBoost': bool, 'MLP': bool, 'RandomForest': bool, 'SVM': bool, ...}
    n               - configurations per algorithm
    """
    _add_repo_root_to_path()
    from meta_learning import EvalParserSVM, EvalParserAdaBoost, EvalParserMLP, EvalParserRandomForest
    parsers = [
        ('AdaBoost', ensemble.AdaBoostClassifier, EvalParserAdaBoost.get_optimal_hyperparameters_adaboost),
        ('MLP', neural_network.MLPClassifier, EvalParserMLP.get_optimal_hyperparameters_mlp),
        ('RandomForest', ensemble.RandomForestClassifier,
         EvalParserRandomForest.get_optimal_hyperparameters_randomforest),
        ('SVM', svm.SVC, EvalParserSVM.get_optimal_hyperparameters_svm),
    ]
    configs = []
    for name, model_class, get_hps in parsers:
        if not used_algorithms.get(name):
            continue
        if verbose:
            print('\n%s: meta-learning started' % name)
        df_hps = get_hps(closest_dids, n, 'automl', False)
        if df_hps.empty:
            continue
        df_hps = df_hps.drop(columns=['function', 'value'])
        if verbose:
            print(df_hps.to_string())
        for params in df_hps.to_dict('records'):
            for key in params.keys():
                value = params[key]
                if isinstance(value, str):  # options removed from scikit-learn
                    value = re.sub(r'min_impurity_split=[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?,', '', value)
                    value = re.sub(r'presort=(False|True|deprecated),', '', value, flags=re.IGNORECASE)
                params[key] = parse_hyperparameter(value)
            configs.append([name, model_class, _modernize(model_class, params)])
    return configs


def _modernize(model_class, params):
    """Translate parameters of the old scikit-learn versions recorded on OpenML to current ones."""
    params = dict(params)
    if params.get('max_features') == 'auto':  # removed in 1.3; meant sqrt for classifiers
        params['max_features'] = 'sqrt'
    if params.get('gamma') == 'auto_deprecated':  # 0.20-0.21 placeholder that behaved as 'auto'
        params['gamma'] = 'auto'
    if 'base_estimator' in params:  # renamed in 1.2, removed in 1.4
        params['estimator'] = params.pop('base_estimator')
    valid = model_class().get_params()
    return {k: v for k, v in params.items() if k in valid}


class ModelSelection:
    def __init__(self, experiment_name, duration, min_accuracy,
                 max_model_memory, max_prediction_time, max_train_time,
                 used_algorithms, metric, validation, iterations,
                 resampling=None, metalearning=False, mlr_n=1, ensembling=False, n_estimators='all', max_jobs=1,
                 random_state=42):
        """
        max_model_memory    - bytes (size of the pickled fitted model)
        max_prediction_time - milliseconds for a single-row predict()
        max_train_time      - seconds for fitting the model once (the slowest fold)
        duration            - seconds for the search. Checked between trials, so a slow trial can overrun it.
        """
        print('Loading started')
        self.resampling = resampling
        self.metalearning = metalearning
        self.mlr_n = mlr_n
        self.ensembling = ensembling
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.status = ''
        self.optimal_results = []
        self.results_excel = pd.DataFrame(columns=RESULT_COLUMNS)
        self.trials = None
        self._fitted = {}

        self.original_x = None
        self.original_y = None
        self.original_num_cols = None
        self.original_cat_cols = None
        self.label_encoder = None

        self.max_jobs = max_jobs
        self.CV_jobs = self.max_jobs

        self.experiment_name = experiment_name
        self.duration = duration
        self.min_accuracy = min_accuracy
        self.max_model_memory = max_model_memory
        self.max_prediction_time = max_prediction_time
        self.max_train_time = max_train_time
        self.iterations = iterations

        self.used_algorithms = used_algorithms
        self.validation = validation

        # tested: accuracy, roc_auc, balanced_accuracy
        self.metric = metric
        self.metric_original = metric
        if self.metric == 'f1_micro':
            self.metric = make_scorer(f1_score, greater_is_better=True, average="micro")
        if self.metric == 'f1_macro':
            self.metric = make_scorer(f1_score, greater_is_better=True, average="macro")

        self.valtype = ''
        self.cv_splits = None
        cv_splits = {"3 fold CV": 3, "5 fold CV": 5, "10 fold CV": 10}
        if self.validation in cv_splits:
            self.cv_splits = cv_splits[self.validation]
            self.valtype = 'CV'
            # Shuffled and stratified: with plain KFold on a dataset sorted by class, most validation
            # folds contained a single class.
            self.kfold = StratifiedKFold(n_splits=self.cv_splits, shuffle=True, random_state=random_state)
        elif self.validation == "holdout":
            self.valtype = 'H'
        else:
            raise ValueError('Unknown validation type: %r' % (self.validation,))

        self.models = ModelHolder().get_approved_models(self.used_algorithms)
        print('Loading ended')
        print()

    ##################################################
    #           Preprocessing / pipelines            #
    ##################################################
    def _make_preprocessor(self):
        """Imputation and categorical encoding, fitted inside each training fold.

        Output columns: numeric features first, then categorical features.
        """
        transformers = []
        if self.num_features:
            transformers.append(('num', make_pipeline(FunctionTransformer(to_float),
                                                      SimpleImputer(strategy='median', keep_empty_features=True)),
                                 self.num_features))
        if self.cat_features:
            transformers.append(('cat', make_pipeline(FunctionTransformer(to_str),
                                                      OrdinalEncoder(handle_unknown='use_encoded_value',
                                                                     unknown_value=-1)),
                                 self.cat_features))
        # A plain ColumnTransformer (not a Pipeline): imblearn does not accept Pipelines as intermediate steps
        return ColumnTransformer(transformers, remainder='drop', sparse_threshold=0)

    def _make_pipeline(self, clf):
        steps = [('preprocessing', self._make_preprocessor())]
        if self.resampling is not None:
            from imblearn.pipeline import Pipeline as ImbPipeline
            from resampling import make_samplers
            n_num = len(self.num_features)
            cat_after_prep = list(range(n_num, n_num + len(self.cat_features)))
            samplers = make_samplers(self.resampling, self.x.shape[0], n_num + len(self.cat_features),
                                     self.num_features, cat_after_prep, random_state=self.random_state)
            steps += [('resampling_%d' % i, s) for i, s in enumerate(samplers)]
            return ImbPipeline(steps + [('model', clf)])
        return Pipeline(steps + [('model', clf)])

    def _evaluate(self, pipeline):
        """Returns (score, memory bytes, single-row predict ms, max fit seconds)."""
        if self.valtype == 'CV':
            res = cross_val_score(pipeline, self.x, self.y, cv=self.kfold, scoring=self.metric, n_jobs=self.CV_jobs)
            return res['test_score'].mean(), res['memory_fited'].max(), res['inference_time'].max(), \
                res['fit_time'].max()
        res = split_val_score(pipeline, self.x_train, self.x_test, self.y_train, self.y_test, scoring=self.metric)
        return res['test_score'], res['memory_fited'], res['inference_time'], res['fit_time']

    def _is_feasible(self, accuracy, mem, pred_time, fit_time):
        return (accuracy >= self.min_accuracy and mem <= self.max_model_memory and
                pred_time <= self.max_prediction_time and fit_time <= self.max_train_time)

    ##################################################
    #                    Search                      #
    ##################################################
    def fit(self, x, y, num_features=None, cat_features=None, txt_features=None):
        """
        x            - features only (do not include the label column)
        num_features - indices of numeric columns of x
        cat_features - indices of categorical columns of x
        If neither is given, all columns are treated as numeric. Text columns are not supported.
        """
        num_features = list(num_features or [])
        cat_features = list(cat_features or [])
        if txt_features:
            print('Text features are not supported yet and will be ignored:', list(txt_features))
        if not num_features and not cat_features:
            num_features = list(range(x.shape[1]))
        self.original_x = x.copy()
        self.original_y = np.asarray(y).copy()
        self.original_num_cols = num_features.copy()
        self.original_cat_cols = cat_features.copy()
        self.num_features = num_features
        self.cat_features = cat_features
        print('Original x shape', x.shape, 'y shape', self.original_y.shape)

        # Search on integer labels (XGBoost needs 0..K-1); returned models decode them again.
        self.x = x
        self.label_encoder = LabelEncoder().fit(self.original_y)
        self.y = self.label_encoder.transform(self.original_y)

        if self.valtype == 'H':
            counts = np.bincount(self.y)
            stratify = self.y if counts.min() >= 2 else None
            self.x_train, self.x_test, self.y_train, self.y_test = \
                train_test_split(self.x, self.y, test_size=0.2, stratify=stratify, random_state=self.random_state)

        def build_model(args):
            model_name = args['name']
            params = args.get('param')

            if args['name'] == 'SVM':
                clf = args['model'](
                    kernel=params['kernel'],
                    gamma=params['gamma'],
                    C=params['C'],
                    degree=params['degree']
                )
                if args['scale'] == True:
                    clf = make_pipeline(StandardScaler(), clf)

            elif args['name'] == 'XGBoost':
                params = dict(params)
                for key in ('n_estimators', 'max_depth'):
                    params[key] = int(params[key])
                clf = args['model'](random_state=self.random_state, **params)

            elif args['name'] == 'RandomForest':
                clf = args['model'](
                    max_features=params['max_features'],
                    min_samples_leaf=params['min_samples_leaf'],
                    bootstrap=params['bootstrap'])

            elif args['name'] == 'KNeighbors':
                clf = args['model'](
                    n_neighbors=int(params['n_neighbors'])
                )

            elif args['name'] in ('AdaBoost', 'Bagging(SVC)'):
                params = dict(params)
                base = params['estimator']['model']()
                base.set_params(**params['estimator']['param'])
                params['estimator'] = base
                clf = args['model']()
                clf.set_params(**params)
                if args.get('scale') == True:
                    clf = make_pipeline(StandardScaler(), clf)

            elif args['name'] == 'LinearSVC':
                clf = args['model'](
                    C=params['C'],
                    tol=params['tol'],
                    dual=params['dual'],
                    max_iter=params['max_iter'])
                if args['scale'] == True:
                    clf = make_pipeline(StandardScaler(), clf)

            elif args['name'] == 'HistGB':
                clf = args['model'](
                    learning_rate=params['learning_rate'],
                    max_iter=params['max_iter'],
                    max_depth=params['max_depth'],
                    min_samples_leaf=params['min_samples_leaf'],
                    l2_regularization=params['l2_regularization'],
                )

            elif args['name'] == 'MLP':
                clf = args['model'](
                    hidden_layer_sizes=params['hidden_layer_sizes'],
                    activation=params['activation'],
                    solver=params['solver'],
                    learning_rate=params['learning_rate'],
                    learning_rate_init=params['learning_rate_init'],
                    max_iter=params['max_iter'],
                )
                if args['scale'] is True:
                    clf = make_pipeline(StandardScaler(), clf)

            elif args['name'] == 'LabelSpreading':
                clf = args['model'](
                    kernel=params['kernel'],
                    gamma=params['gamma'],
                    n_neighbors=params['n_neighbors'],
                    alpha=params['alpha'],
                    max_iter=params['max_iter'],
                    tol=params['tol'],
                )

            elif args['name'] == 'LDA':
                clf = args['model'](
                    solver=params['solver'],
                    shrinkage=params['shrinkage'],
                    tol=params['tol'],
                )

            elif args['name'] == 'QDA':
                clf = args['model'](
                    reg_param=params['reg_param'],
                )

            elif args['name'] in ('DecisionTree', 'xRandTrees'):
                clf = args['model']()
                clf.set_params(**params)

            elif args['name'] == 'MetaLearning':
                clf = params[1]()
                meta_params = dict(params[2])
                if 'base_estimator' in meta_params:  # renamed in scikit-learn 1.2
                    meta_params['estimator'] = meta_params.pop('base_estimator')
                valid = clf.get_params()
                clf.set_params(**{k: v for k, v in meta_params.items() if k in valid})
                model_name = model_name + params[0]

            else:
                clf = args['model']()

            return clf, model_name

        def objective_func(args):
            print(args['name'], args.get('param'))
            try:
                clf, model_name = build_model(args)
                pipeline = self._make_pipeline(clf)
                start_timer = perf_counter()
                accuracy, mem, pred_time, fit_time = self._evaluate(pipeline)
                time_all = perf_counter() - start_timer
            except Exception as e:  # a broken configuration must not stop the whole search
                print('Trial failed:', repr(e)[:300])
                print('')
                return {'status': STATUS_FAIL, 'feasible': False, 'model_name': args['name'], 'error': repr(e)}

            print(accuracy)
            print('')
            # Infeasible trials are reported as failed, so TPE does not learn from a fake loss
            # and they can never be selected as a result.
            feasible = bool(np.isfinite(accuracy)) and self._is_feasible(accuracy, mem, pred_time, fit_time)
            return {
                'loss': -accuracy,
                'status': STATUS_OK if feasible else STATUS_FAIL,
                'feasible': feasible,
                'accuracy': accuracy,
                'model_memory': mem,
                'prediction_time': pred_time,
                'train_time': time_all,
                'model_name': model_name,
                'model': pipeline,  # unfitted; see get_model()
            }

        # Preparing to search
        trials = Trials()
        hyper_space_list = []
        for model in self.models:
            hyper_space_list.append(model.search_space)

        ##################################################
        #              Meta-learning                     #
        ##################################################
        if self.metalearning == True:
            warnings.warn('metalearning=True is experimental: on 52 held-out OpenML datasets its warm start '
                          'showed no measurable benefit over defaults (see benchmarks/RESULTS.md).', UserWarning)
            meta_space = self._metalearning_space()
            if meta_space:
                hyper_space_list.append({'name': 'MetaLearning', 'param': hp.choice('Algorithm_Params', meta_space)})

        if not hyper_space_list:
            raise ValueError('No algorithms selected')

        # create hyperparameter space
        space = hp.choice('classifier', hyper_space_list)

        # Start search
        try:
            fmin(objective_func, space, algo=tpe.suggest, max_evals=self.iterations, trials=trials,
                 timeout=self.duration, rstate=np.random.default_rng(self.random_state))
            self.status = 'OK'
        except hyperopt.exceptions.AllTrialsFailed:
            print('No solutions found. Try a different algorithm or change the requirements')
            self.status = 'no_solution'
        except KeyboardInterrupt:
            print('Execution stopped manually')
            self.status = 'exit'
        self.trials = trials

        evaluated = [r for r in trials.results if 'accuracy' in r]
        self.results_excel = pd.DataFrame(
            [(r['accuracy'], r['model'], r['model_name'], r['model_memory'], r['prediction_time'], r['train_time'])
             for r in evaluated], columns=RESULT_COLUMNS)
        self.results_excel['feasible'] = [r['feasible'] for r in evaluated]

        self.optimal_results = [
            (r['accuracy'], r['model'], r['model_name'], r['model_memory'], r['prediction_time'], r['train_time'])
            for r in evaluated if r['feasible']]
        self.optimal_results.sort(key=lambda val: val[0], reverse=True)
        self._fitted = {}
        if not self.optimal_results:
            self.status = 'no_solution'
            return self

        ##################################################
        #               Ensembling                       #
        ##################################################
        if self.ensembling is True:
            self._add_ensembles()

        # The search only evaluated clones; refit the best model on all the data so that
        # optimal_results[0][1] and the saved models can predict.
        try:
            self.get_model(0)
        except IndexError:
            print('No model satisfies the requirements after refitting on all the data')
            self.status = 'no_solution'
        return self

    def _metalearning_space(self):
        # Imported lazily: needs pymfe and the OpenML evaluation results
        _add_repo_root_to_path()
        from meta_learning.util.utils import get_nearest_dids, extract_meta_features

        # With a holdout, the validation rows must not influence which configurations are tried.
        # (In CV mode every row is used both to pick the warm start and to score it; judge the
        # warm start on data kept out of fit() altogether.)
        x_meta, y_meta = (self.x_train, self.y_train) if self.valtype == 'H' else (self.x, self.y)
        x_encoded = self._make_preprocessor().fit_transform(x_meta)
        n_num = len(self.num_features)
        cat_after_prep = list(range(n_num, n_num + len(self.cat_features)))
        metafeatures = extract_meta_features(x_encoded, y_meta, cat_after_prep)
        closest_dids = get_nearest_dids(metafeatures)
        return meta_learned_configs(closest_dids, self.used_algorithms, self.mlr_n)

    def _add_ensembles(self):
        # [( '1_SVM', pipeline ), ( '2_RandomForest', pipeline ), ..., etc]
        estimators = [(str(i + 1) + '_' + str(r[2]), r[1]) for i, r in enumerate(self.optimal_results)]
        if self.n_estimators == 'all':
            pass
        elif isinstance(self.n_estimators, int) and self.n_estimators > 1:
            estimators = estimators[:self.n_estimators]
        else:
            raise ValueError("n_estimators - wrong parameter value")
        if len(estimators) < 2:
            print('Ensembling skipped: fewer than 2 feasible models')
            return

        voting = 'soft' if all(hasattr(est, 'predict_proba') for _, est in estimators) else 'hard'
        candidates = [
            ('EnsemblingVotingClassifier', VotingClassifier(estimators, voting=voting)),
            ('EnsemblingStackingClassifier',
             StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(max_iter=1000))),
        ]
        for name, clf in candidates:
            start_timer = perf_counter()
            try:
                accuracy, mem, pred_time, fit_time = self._evaluate(clf)
            except Exception as e:
                print(name, 'failed:', repr(e)[:300])
                continue
            row = (accuracy, clf, name, mem, pred_time, perf_counter() - start_timer)
            feasible = self._is_feasible(accuracy, mem, pred_time, fit_time)
            print(name, accuracy, '' if feasible else '(violates the model requirements)')
            self.results_excel.loc[len(self.results_excel)] = list(row) + [feasible]
            if feasible:
                self.optimal_results.append(row)
        self.optimal_results.sort(key=lambda val: val[0], reverse=True)
        self._fitted = {}

    def _deployed_cost(self, fitted):
        """(bytes written by joblib.dump, median single-row predict ms) of the model that is saved."""
        buf = io.BytesIO()
        joblib.dump(fitted, buf)
        row = self.x.iloc[:1] if hasattr(self.x, 'iloc') else self.x[:1]
        fitted.predict(row)  # warm-up
        times = []
        for _ in range(5):
            start = perf_counter()
            fitted.predict(row)
            times.append(perf_counter() - start)
        return buf.getbuffer().nbytes, 1000.0 * float(np.median(times))

    def get_model(self, i=0):
        """Returns the i-th best model, fitted on all the data passed to fit().

        The returned model takes rows with the same columns as ``x`` and predicts the original labels.
        Models are refitted lazily (and cached), because the search only fits clones inside the folds.
        A refit model can be larger or slower than its fold models (k-NN stores every row), so the
        refit model is measured again; one that breaks max_model_memory or max_prediction_time is
        dropped from optimal_results, marked infeasible, and the next one is used.
        Raises IndexError when no model is left.
        """
        while i not in self._fitted:
            if i >= len(self.optimal_results):
                raise IndexError('no model %d satisfies the requirements' % i)
            accuracy, model, name, mem, pred_time, train_time = self.optimal_results[i]
            fitted = LabelDecodingClassifier(model).fit(self.x, self.original_y)
            size, latency = self._deployed_cost(fitted)
            if size <= self.max_model_memory and latency <= self.max_prediction_time:
                self._fitted[i] = fitted
                self.optimal_results[i] = (accuracy, fitted, name, size, latency, train_time)
                continue
            print('%s refitted on all rows: %d bytes, %.2f ms, over the limits; dropped' % (name, size, latency))
            rows = self.results_excel['model'].map(lambda m: m is model)
            self.results_excel.loc[rows, ['model_memory', 'prediction_time_ms', 'feasible']] = [size, latency, False]
            del self.optimal_results[i]
            self._fitted = {k - (k > i): v for k, v in self._fitted.items()}
        return self._fitted[i]

    def save_results(self, n_best='All', save_excel=True, save_config=True):
        path = os.path.join(os.getcwd(), self.experiment_name)
        os.makedirs(path, exist_ok=True)

        if not self.optimal_results:
            print('No model satisfies the requirements, nothing to save')
        else:
            named = {"All": len(self.optimal_results), None: 0, "The best": 1, "Top 5": 5, "Top 10": 10,
                     "Top 25": 25, "Top 50": 50}
            model_num = n_best if isinstance(n_best, int) else named[n_best]
            i = 0
            while i < min(model_num, len(self.optimal_results)):
                try:
                    model = self.get_model(i)  # may drop models that break the limits after refitting
                except IndexError:
                    break
                name = str(i + 1) + '_' + str(self.optimal_results[i][2]) + '_' + str(self.optimal_results[i][0])
                print('Save model: ' + name)
                joblib.dump(model, os.path.join(path, name + '.joblib'))
                i += 1

        if save_excel == True:
            self.results_excel.sort_values(by='accuracy', ascending=False).to_excel(
                os.path.join(path, self.experiment_name + "_results.xlsx"))

        if save_config == True:
            import config
            import copy
            cfg = copy.deepcopy(config.default_config)

            # need because when use api you don't have default config.json
            cfg['task'] = 'classification'
            cfg['experiment_name'] = self.experiment_name
            cfg['model_requirements']['min_accuracy'] = self.min_accuracy
            cfg['model_requirements']['max_memory'] = self.max_model_memory
            cfg['model_requirements']['max_single_predict_time'] = self.max_prediction_time
            cfg['model_requirements']['max_train_time'] = self.max_train_time
            cfg['search_space'] = self.used_algorithms
            cfg['search_options']['duration'] = self.duration
            cfg['search_options']['iterations'] = self.iterations
            cfg['search_options']['metric'] = self.metric_original
            cfg['search_options']['validation'] = self.validation
            cfg['search_options']['saved_top_models_amount'] = n_best
            cfg['paths']['DS_abs_path'] = None
            cfg['paths']['CD_abs_path'] = None
            config.save_config(cfg, os.path.join(path, 'config.json'))
            if self.trials is not None:
                joblib.dump(self.trials, os.path.join(path, 'hyperopt_trials.pkl'))

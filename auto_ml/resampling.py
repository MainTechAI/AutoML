from imblearn.over_sampling import SMOTE, SMOTENC, SMOTEN
from imblearn.under_sampling import AllKNN, RandomUnderSampler
from imblearn.combine import SMOTEENN
from collections import Counter


def make_samplers(rtype, n_rows, n_cols, num_features, cat_features, random_state=42):
    """
    Returns the list of imblearn samplers for a resampling strategy.

     'under'    - Under-sampling
     'over'     - Over-sampling
     'combined' - Over-sampling combined with under-sampling
     'auto'     - not implemented

    The samplers are meant to be used as steps of an imblearn Pipeline, so that they are fitted on
    the training folds only. Resampling the whole dataset before cross-validation puts synthetic or
    removed rows into the validation folds and makes the reported score unreliable.
    ``cat_features`` are column indices in the matrix the samplers will receive.
    """
    numeric = len(num_features) != 0
    categorical = len(cat_features) != 0
    if not numeric and not categorical:
        raise ValueError("There is no categorical or numeric features")

    if (n_rows <= n_cols) and (rtype == 'under'):
        rtype = 'over'
        print('samples <= features, resampling strategy replaced to over-sampling')

    def over():
        if not categorical:
            return SMOTE(sampling_strategy='not majority', random_state=random_state)
        if numeric:
            return SMOTENC(categorical_features=list(cat_features), sampling_strategy='not majority',
                           random_state=random_state)
        return SMOTEN(sampling_strategy='not majority', random_state=random_state)

    if rtype == 'under':
        if not categorical:
            return [AllKNN(sampling_strategy='not minority')]
        return [RandomUnderSampler(random_state=random_state, sampling_strategy='majority')]
    if rtype == 'over':
        return [over()]
    if rtype == 'combined':
        if not categorical:
            return [SMOTEENN(random_state=random_state)]
        return [over(), RandomUnderSampler(random_state=random_state, sampling_strategy='majority')]
    if rtype == 'auto':
        raise NotImplementedError("resampling='auto' is not implemented")
    raise ValueError("Wrong resampling type: %r" % (rtype,))


def resample_data(x, y, num_features, cat_features, rtype):
    """
    Resamples a dataset once and returns x and y after resampling.

    Do not use this before cross-validation (see ``make_samplers``). ModelSelection does not call it.
    """
    print('Class distribution before resampling:', list(Counter(y).items()))
    n_row, n_col = x.shape
    for sampler in make_samplers(rtype, n_row, n_col, num_features, cat_features):
        print(type(sampler).__name__, 'is used for resampling')
        x, y = sampler.fit_resample(x, y)
    print('Class distribution after resampling:', list(Counter(y).items()))
    return x, y

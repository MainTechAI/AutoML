"""Compatibility patch for hyperopt 0.2.7 (its last release) on NumPy >= 2.5.

hyperopt's pyll ``bincount`` calls ``np.bincount(..., minlength=None)``, which NumPy 2.5 rejects
("use 0 instead of None for minlength"). TPE calls it for every ``hp.choice`` once the random
start-up trials are done, so without this patch every search longer than 20 trials crashed.
"""
import numpy as np
from hyperopt.pyll import scope


def _bincount(x, offset=0, weights=None, minlength=None, p=None):
    y = np.asarray(x, dtype="int")
    if p is not None and np.ndim(p) == 2:  # pchoice passes p repeated per observation
        minlength = len(p[0])
    return np.bincount(y - offset, weights, minlength or 0)


scope._impls["bincount"] = _bincount

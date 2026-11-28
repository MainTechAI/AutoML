"""Compatibility patch for hyperopt < 0.3 on NumPy >= 2.5.

hyperopt 0.2.7's pyll ``bincount`` calls ``np.bincount(..., minlength=None)``, which NumPy 2.5 rejects
("use 0 instead of None for minlength"). TPE calls it for every ``hp.choice`` once the random
start-up trials are done, so every search longer than 20 trials crashed. hyperopt 0.3.0 (July 2026)
fixes this; the patch only applies to older versions.
"""
import hyperopt
import numpy as np
from hyperopt.pyll import scope


def _version(v):
    return tuple(int(p) for p in v.split(".")[:2] if p.isdigit())


def _bincount(x, offset=0, weights=None, minlength=None, p=None):
    y = np.asarray(x, dtype="int")
    if p is not None and np.ndim(p) == 2:  # pchoice passes p repeated per observation
        minlength = len(p[0])
    return np.bincount(y - offset, weights, minlength or 0)


if _version(hyperopt.__version__) < (0, 3):
    scope._impls["bincount"] = _bincount

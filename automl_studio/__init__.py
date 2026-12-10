"""AutoML Studio: a local web app for building classifiers without writing code.

Start it with ``python -m automl_studio``. See automl_studio/README.md.
"""
__version__ = "2.5.1"

# A PyTorch build downloaded in Settings > Runtime goes on sys.path here, before anything else is imported, so the
# server and every run process (which import this package first) find it. See runtimes.py.
try:
    from . import runtimes as _runtimes
    _runtimes.activate()
except Exception:  # noqa: BLE001 - a broken runtime folder must never keep the studio from starting
    pass

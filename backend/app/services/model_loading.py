"""Loads a saved model file with a clear error message.

Model files (*.joblib) are generated on THIS computer by scripts\\run_models.ps1 and depend on the installed scikit-learn
version: a file made with another version can fail to load (for example "TypeError: __cinit__() takes exactly 4 positional
arguments"). That is not a bug in the project, only a stale file, so the message says how to fix it.
Only load model files made by this project: joblib files can run code when loaded.
"""
from pathlib import Path

import joblib


class ModelLoadError(RuntimeError):
    pass


def load_artifact(path):
    path = Path(path)
    if not path.exists():
        raise ModelLoadError(f"Model file '{path.name}' not found. Create it with:  .\\scripts\\run_models.ps1  "
                             "(first time: .\\scripts\\run_all.ps1)")
    try:
        return joblib.load(path)
    except Exception as exc:
        try:
            import sklearn
            version = sklearn.__version__
        except Exception:  # pragma: no cover
            version = "unknown"
        raise ModelLoadError(
            f"Model file '{path.name}' could not be loaded ({type(exc).__name__}: {exc}). It was most likely saved with a "
            f"different scikit-learn version than the one installed here ({version}). Re-create the models with:  "
            ".\\scripts\\run_models.ps1") from exc

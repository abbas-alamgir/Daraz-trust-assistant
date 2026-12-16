"""Clear errors for missing or stale model files.  Run from the project root:   python -m pytest backend/tests -q"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.services.model_loading import ModelLoadError, load_artifact  # noqa: E402


def test_missing_file_says_how_to_create_it(tmp_path):
    with pytest.raises(ModelLoadError, match="run_models"):
        load_artifact(tmp_path / "nope.joblib")


def test_unreadable_file_names_the_likely_cause(tmp_path):
    bad = tmp_path / "stale.joblib"
    bad.write_bytes(b"this is not a model")
    with pytest.raises(ModelLoadError) as e:
        load_artifact(bad)
    assert "scikit-learn" in str(e.value) and "run_models" in str(e.value) and "stale.joblib" in str(e.value)


def test_a_good_file_loads(tmp_path):
    import joblib
    joblib.dump({"a": 1}, tmp_path / "ok.joblib")
    assert load_artifact(tmp_path / "ok.joblib") == {"a": 1}

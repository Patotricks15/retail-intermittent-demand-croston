import numpy as np
import pytest

from forecaster.features.descriptors import describe
from forecaster.features.spec import load_declared_features
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1] / "conf" / "features.yaml"


def test_registry_matches_implemented_descriptors():
    declared = load_declared_features(SPEC)
    implemented = list(describe(np.array([0.0, 1.0, 0.0, 2.0])).keys())
    assert sorted(declared) == sorted(implemented)


def test_registry_rejects_duplicates(tmp_path):
    path = tmp_path / "features.yaml"
    path.write_text("features:\n  - name: adi\n  - name: adi\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_declared_features(path)

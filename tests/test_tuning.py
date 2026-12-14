"""Tuning Lab: per-part recipes, retraining, validation and the experiment log."""

import pytest

from qc import tuning
from qc.config import AppConfig, LocalizationConfig, MethodConfig
from qc.model import QCModel


def _model():
    return QCModel("test", LocalizationConfig(), MethodConfig())


def test_tuning_payload_contains_per_part_recipe():
    p = tuning.payload(_model())
    assert p["localization"]["work_width"] == 640
    assert p["method"]["diff_blur"] == 5
    assert p["method"]["geometry_pos_tol_px"] == MethodConfig().pos_tol_px  # renamed attribute
    assert set(tuning.settings(_model())) == set(p["localization"]) | set(p["method"])


def test_runtime_tuning_changes_without_rebuild():
    m = _model()
    rebuild, changed = tuning.apply_values(
        m, {"detection_blur": 3, "diff_blur": 1, "diff_z_threshold": 7.5}
    )
    assert rebuild is False
    assert set(changed) == {"detection_blur", "diff_blur", "diff_z_threshold"}
    assert m.loc_cfg.detection_blur == 3
    assert m.method_cfg.diff_blur == 1
    assert m.method_cfg.diff_z_threshold == 7.5


def test_representation_change_requires_rebuild():
    m = _model()
    m.n_samples = 15
    rebuild, changed = tuning.apply_values(m, {"diff_representation": "scharr"})
    assert rebuild is True
    assert changed == ["diff_representation"]
    assert m.method_cfg.diff_representation == "scharr"


def test_work_width_change_is_blocked_for_existing_model():
    with pytest.raises(ValueError, match="Teach this part again"):
        tuning.apply_values(_model(), {"work_width": 960})


def test_invalid_value_changes_nothing():
    m = _model()
    with pytest.raises(ValueError, match="pca_margin"):
        tuning.apply_values(m, {"diff_blur": 1, "pca_margin": 99})
    assert m.method_cfg.diff_blur == MethodConfig().diff_blur  # validated before anything is set


def test_config_accepts_per_part_tuning_profiles():
    cfg = AppConfig.from_dict({"tuning_profiles": {"part-a": {"diff_blur": 1}}})
    assert cfg.tuning_profiles["part-a"]["diff_blur"] == 1


def test_experiment_log_numbers_entries(tmp_path):
    m = _model()
    tuning.add_experiment(tmp_path, m, "first", {"tp": 1})
    rows = tuning.add_experiment(tmp_path, m, "second", {"tp": 2})
    assert [r["id"] for r in rows] == [1, 2]
    assert tuning.read_experiments(tmp_path, m.slug)[-1]["note"] == "second"

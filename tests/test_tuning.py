from qc.config import AppConfig, LocalizationConfig, MethodConfig
from qc.model import QCModel
from qc.web.tuning_api import _payload, _set_values


def _model():
    return QCModel("test", LocalizationConfig(), MethodConfig())


def test_tuning_payload_contains_per_part_recipe():
    m = _model()
    p = _payload(m)
    assert p["localization"]["work_width"] == 640
    assert p["method"]["diff_blur"] == 5
    assert "scharr" in {
        "norm",
        "gray",
        "clahe",
        "edges",
        "scharr",
        "canny",
        "binary",
        "adaptive",
        "lab_l",
        "lab_ab",
        "hsv_s",
        "hsv_v",
    }


def test_runtime_tuning_changes_without_rebuild():
    m = _model()
    rebuild, changed = _set_values(m, {"detection_blur": 3, "diff_blur": 1, "diff_z_threshold": 7.5})
    assert rebuild is False
    assert set(changed) == {"detection_blur", "diff_blur", "diff_z_threshold"}
    assert m.loc_cfg.detection_blur == 3
    assert m.method_cfg.diff_blur == 1
    assert m.method_cfg.diff_z_threshold == 7.5


def test_representation_change_requires_rebuild():
    m = _model()
    rebuild, changed = _set_values(m, {"diff_representation": "scharr"})
    assert rebuild is True
    assert changed == ["diff_representation"]
    assert m.method_cfg.diff_representation == "scharr"


def test_work_width_change_is_blocked_for_existing_model():
    m = _model()
    try:
        _set_values(m, {"work_width": 960})
    except ValueError as e:
        assert "Teach this part again" in str(e)
    else:
        raise AssertionError("Changing work width on an existing model must require a fresh teach-in.")


def test_config_accepts_per_part_tuning_profiles():
    cfg = AppConfig.from_dict({
        "tuning_profiles": {
            "part-a": {
                "localization": {"detection_blur": 3},
                "method": {"diff_blur": 1},
            }
        }
    })
    assert cfg.tuning_profiles["part-a"]["method"]["diff_blur"] == 1

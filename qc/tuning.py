"""Per-part tuning: read and change the inspection settings stored in a model.

Every part type (model) is its own recipe. Most settings only change how the learned data is
used and take effect at once. Settings that change *what* was learned (image representations,
decision rule) retrain the model from its stored good references. The working resolution cannot
change on an existing model: detail lost when the references were scaled down cannot be brought
back, so a new resolution needs a new teach-in.

The setup area's Tuning Lab (routes in ``web/setup_api.py``) uses this module;
``QCSystem.tune_model`` applies a change to the active or a stored model.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import valid_detection_blur
from .model import QCModel
from .representations import REPRESENTATIONS

# Numeric method settings: tuning name → (attribute of MethodConfig, minimum, maximum, type)
NUMERIC: dict[str, tuple[str, float, float, type[int] | type[float]]] = {
    "diff_blur": ("diff_blur", 1, 31, int),
    "diff_z_threshold": ("diff_z_threshold", 0.5, 50.0, float),
    "diff_min_area_px": ("diff_min_area_px", 1, 10000, int),
    "geometry_standalone": ("geometry_standalone", 1.0, 5.0, float),
    "edge_standalone": ("edge_standalone", 1.0, 5.0, float),
    "pca_standalone": ("pca_standalone", 1.0, 8.0, float),
    "geometry_pos_tol_px": ("pos_tol_px", 0.1, 100.0, float),
    "geometry_dia_tol_ratio": ("dia_tol_ratio", 0.001, 1.0, float),
    "geometry_shape_tol_ratio": ("shape_tol_ratio", 0.001, 1.0, float),
    "geometry_rim_edge_threshold": ("rim_edge_threshold", 0.01, 1.0, float),
    "edge_tol_px": ("edge_tol_px", 0.05, 20.0, float),
    "edge_rough_px": ("edge_rough_px", 0.01, 20.0, float),
    "edge_band_tol": ("edge_band_tol", 0.001, 1.0, float),
    "edge_min_run_px": ("edge_min_run_px", 1.0, 500.0, float),
    "edge_band_run_px": ("edge_band_run_px", 1.0, 1000.0, float),
    "pca_margin": ("pca_margin", 0.1, 10.0, float),
    "pca_residual_threshold": ("pca_residual_threshold", 0.001, 2.0, float),
}

# Settings with a fixed set of values: name → (config section, allowed values, retrain needed?)
CHOICES: dict[str, tuple[str, tuple[str, ...], bool]] = {
    "rotation_search": ("localization", ("full", "flip", "off"), False),
    "ecc_datum": ("localization", ("auto", "outline", "all"), False),
    "diff_representation": ("method", tuple(REPRESENTATIONS), True),
    "pca_representation": ("method", tuple(REPRESENTATIONS), True),
    "decision": ("method", ("fusion", "or"), True),
}

LOCALIZATION = ("work_width", "detection_blur", "rotation_search", "ecc_datum")
EXPERIMENTS_KEPT = 100  # newest entries of the experiment log per part type


def settings(model: QCModel) -> dict[str, Any]:
    """The tunable settings of ``model`` as one flat dict – the recipe saved in config.json."""
    values: dict[str, Any] = {key: getattr(model.loc_cfg, key) for key in LOCALIZATION}
    for name, (section, _, _) in CHOICES.items():
        if section == "method":
            values[name] = getattr(model.method_cfg, name)
    for name, (attr, *_) in NUMERIC.items():
        values[name] = getattr(model.method_cfg, attr)
    return values


def payload(model: QCModel) -> dict[str, Any]:
    """Settings of ``model`` for the Tuning Lab, grouped by section."""
    values = settings(model)
    return {
        "slug": model.slug,
        "name": model.name,
        "localization": {key: values[key] for key in LOCALIZATION},
        "method": {key: value for key, value in values.items() if key not in LOCALIZATION},
        "sensitivity": dict(model.sensitivity),
        "methods": list(model.methods),
        "version": model.version,
    }


def apply_values(model: QCModel, values: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validates ``values`` and sets them on ``model``.

    Every value is checked before the first one is set, so an invalid entry changes nothing.

    Returns:
        (the model must be retrained, names of the settings that changed)
    """
    checked = [(name, *_validated(model, name, raw)) for name, raw in values.items()]
    changed: list[str] = []
    retrain = False
    for name, value, section, needs_retrain in checked:
        target = model.loc_cfg if section == "localization" else model.method_cfg
        attr = NUMERIC[name][0] if name in NUMERIC else name
        if getattr(target, attr) != value:
            setattr(target, attr, value)
            changed.append(name)
            retrain = retrain or needs_retrain
    return retrain, changed


def _validated(model: QCModel, name: str, raw: Any) -> tuple[Any, str, bool]:
    """One tuning value, checked → (value, config section, retrain needed?).

    ValueError if invalid.
    """
    if name == "work_width":
        if _number(name, raw, int) != model.loc_cfg.work_width:
            raise ValueError(
                "Working resolution cannot be changed on an existing model. Teach this part again "
                "after selecting the new working resolution."
            )
        return model.loc_cfg.work_width, "localization", False
    if name == "detection_blur":
        value = _number(name, raw, int)
        if not valid_detection_blur(value):
            raise ValueError("Detection blur must be 0 or an odd kernel from 3 to 31.")
        return value, "localization", False
    if name in CHOICES:
        section, allowed, retrain = CHOICES[name]
        if str(raw) not in allowed:
            raise ValueError(f"{name} = {raw!r} – allowed: {', '.join(allowed)}")
        if retrain and str(raw) != getattr(model.method_cfg, name) and model.n_samples < 3:
            raise ValueError(
                "The model has fewer than 3 references; it cannot be retrained safely."
            )
        return str(raw), section, retrain
    if name in NUMERIC:
        _, low, high, kind = NUMERIC[name]
        value = _number(name, raw, kind)
        if not low <= value <= high:
            raise ValueError(f"{name} must be between {low:g} and {high:g}.")
        return value, "method", False
    raise ValueError(f"Unknown tuning setting: {name}")


def _number(name: str, raw: Any, kind: type[int] | type[float]) -> int | float:
    try:
        return kind(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number.") from None


def retrain(model: QCModel) -> QCModel:
    """Next version of ``model``.

    Trained from its stored good references with its current settings.
    """
    refs = model.reference_frames()
    if len(refs) < 3:
        raise ValueError(
            "The model has fewer than 3 stored references; it cannot be retrained safely."
        )
    new = QCModel.train(
        model.name, refs, model.loc_cfg, model.method_cfg, model.mm_per_px, accepted=model.accepted
    )
    new.created, new.sensitivity, new.camera_profile = (
        model.created,
        dict(model.sensitivity),
        model.camera_profile,
    )
    new.calibration, new.rules, new.history = (
        model.calibration,
        list(model.rules),
        list(model.history),
    )
    new.version = model.version + 1
    return new


# ---------------------------------------------------------------- experiment log
def read_experiments(folder: Path, slug: str) -> list[dict[str, Any]]:
    """Saved test runs of a part type (oldest first); an unreadable file counts as empty."""
    try:
        rows = json.loads((folder / f"{slug}.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return rows if isinstance(rows, list) else []


def add_experiment(
    folder: Path, model: QCModel, note: str, results: dict[str, Any]
) -> list[dict[str, Any]]:
    """Stores a test run with the model's current settings; returns the updated log."""
    rows = read_experiments(folder, model.slug)
    rows.append(
        {
            "id": max((int(r.get("id", 0)) for r in rows), default=0) + 1,
            "time": datetime.now().isoformat(timespec="seconds"),
            "note": note,
            "settings": payload(model),
            "results": results,
        }
    )
    rows = rows[-EXPERIMENTS_KEPT:]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{model.slug}.json"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)  # atomic: a crash never leaves half a file
    return rows

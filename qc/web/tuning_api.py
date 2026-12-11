"""Per-part tuning and experiment API for the setup technician.

The model itself is the persistent recipe: every part type can carry different
inspection parameters. Runtime-safe parameters are applied immediately; parameters
that change learned representations rebuild the model from its stored good references.
Changing working resolution is deliberately blocked here because a higher resolution
cannot be reconstructed from already-downsampled reference images; that requires a
fresh teach-in with the desired acquisition/working resolution.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import Blueprint, jsonify, request
from flask.typing import ResponseReturnValue

from ..model import QCModel
from ..config import AppConfig
from .operator_api import auth, body, ok, system

bp = Blueprint("tuning", __name__, url_prefix="/api")


RUNTIME_METHOD = {
    "diff_blur": (1, 31, int),
    "diff_z_threshold": (0.5, 50.0, float),
    "diff_min_area_px": (1, 10000, int),
    "geometry_standalone": (1.0, 5.0, float),
    "edge_standalone": (1.0, 5.0, float),
    "pca_standalone": (1.0, 8.0, float),
    "geometry_pos_tol_px": (0.1, 100.0, float),
    "geometry_dia_tol_ratio": (0.001, 1.0, float),
    "geometry_shape_tol_ratio": (0.001, 1.0, float),
    "geometry_rim_edge_threshold": (0.01, 1.0, float),
    "edge_tol_px": (0.05, 20.0, float),
    "edge_rough_px": (0.01, 20.0, float),
    "edge_band_tol": (0.001, 1.0, float),
    "edge_min_run_px": (1.0, 500.0, float),
    "edge_band_run_px": (1.0, 1000.0, float),
    "pca_margin": (0.1, 10.0, float),
    "pca_residual_threshold": (0.001, 2.0, float),
}

REBUILD_FIELDS = {"diff_representation", "pca_representation", "decision"}
LOC_FIELDS = {"detection_blur", "rotation_search", "ecc_datum"}
BLOCKED_FIELDS = {"work_width"}

REPRESENTATIONS = (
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
)


def _model(slug: str) -> QCModel:
    path = system().models.path(slug)
    if system().model is not None and system().model.slug == slug:
        return system().model
    return QCModel.load(path)


def _payload(model: QCModel) -> dict[str, Any]:
    l, m = model.loc_cfg, model.method_cfg
    return {
        "slug": model.slug,
        "name": model.name,
        "localization": {
            "work_width": l.work_width,
            "detection_blur": l.detection_blur,
            "rotation_search": l.rotation_search,
            "ecc_datum": l.ecc_datum,
        },
        "method": {
            "diff_representation": m.diff_representation,
            "pca_representation": m.pca_representation,
            "decision": m.decision,
            "diff_blur": m.diff_blur,
            "diff_z_threshold": m.diff_z_threshold,
            "diff_min_area_px": m.diff_min_area_px,
            "geometry_standalone": m.geometry_standalone,
            "edge_standalone": m.edge_standalone,
            "pca_standalone": m.pca_standalone,
            "geometry_pos_tol_px": m.pos_tol_px,
            "geometry_dia_tol_ratio": m.dia_tol_ratio,
            "geometry_shape_tol_ratio": m.shape_tol_ratio,
            "geometry_rim_edge_threshold": m.rim_edge_threshold,
            "edge_tol_px": m.edge_tol_px,
            "edge_rough_px": m.edge_rough_px,
            "edge_band_tol": m.edge_band_tol,
            "edge_min_run_px": m.edge_min_run_px,
            "edge_band_run_px": m.edge_band_run_px,
            "pca_margin": m.pca_margin,
            "pca_residual_threshold": m.pca_residual_threshold,
        },
        "sensitivity": dict(model.sensitivity),
        "methods": list(model.methods),
        "version": model.version,
    }


def _set_values(model: QCModel, values: dict[str, Any]) -> tuple[bool, list[str]]:
    """Apply validated settings; returns (needs_rebuild, changed_keys)."""
    loc, m = model.loc_cfg, model.method_cfg
    changed: list[str] = []
    rebuild = False

    for key, raw in values.items():
        if key in BLOCKED_FIELDS:
            try:
                value = int(raw)
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be an integer.") from None
            if value != loc.work_width:
                raise ValueError(
                    "Working resolution cannot be changed on an existing model. "
                    "Teach this part again after selecting the new working resolution."
                )
            continue

        if key in LOC_FIELDS:
            if key == "detection_blur":
                try:
                    value = int(raw)
                except (TypeError, ValueError):
                    raise ValueError("Detection blur must be an integer.") from None
                if value != 0 and (value < 3 or value > 31 or value % 2 == 0):
                    raise ValueError("Detection blur must be 0 or an odd kernel from 3 to 31.")
                if value != loc.detection_blur:
                    loc.detection_blur = value
                    changed.append(key)
            elif key == "rotation_search":
                value = str(raw)
                if value not in ("full", "flip", "off"):
                    raise ValueError("Rotation search must be full, flip or off.")
                if value != loc.rotation_search:
                    loc.rotation_search = value
                    changed.append(key)
            elif key == "ecc_datum":
                value = str(raw)
                if value not in ("auto", "outline", "all"):
                    raise ValueError("ECC datum must be auto, outline or all.")
                if value != loc.ecc_datum:
                    loc.ecc_datum = value
                    changed.append(key)
            continue

        if key in REBUILD_FIELDS:
            if key in ("diff_representation", "pca_representation"):
                value = str(raw)
                if value not in REPRESENTATIONS:
                    raise ValueError(f"{key}: unsupported representation {value!r}.")
            else:
                value = str(raw)
                if value not in ("fusion", "or"):
                    raise ValueError("Decision must be fusion or or.")
            if getattr(m, key) != value:
                setattr(m, key, value)
                changed.append(key)
                rebuild = True
            continue

        if key in RUNTIME_METHOD:
            lo, hi, typ = RUNTIME_METHOD[key]
            try:
                value = typ(raw)
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be numeric.") from None
            if not lo <= value <= hi:
                raise ValueError(f"{key} must be between {lo:g} and {hi:g}.")
            target = {
                "geometry_pos_tol_px": "pos_tol_px",
                "geometry_dia_tol_ratio": "dia_tol_ratio",
                "geometry_shape_tol_ratio": "shape_tol_ratio",
                "geometry_rim_edge_threshold": "rim_edge_threshold",
            }.get(key, key)
            if getattr(m, target) != value:
                setattr(m, target, value)
                changed.append(key)
            continue

        raise ValueError(f"Unknown tuning setting: {key}")

    return rebuild, changed


def _rebuild(model: QCModel) -> QCModel:
    refs = model.reference_frames()
    if len(refs) < 3:
        raise ValueError("The model has fewer than 3 stored references; it cannot be rebuilt safely.")
    rebuilt = QCModel.train(
        model.name,
        refs,
        model.loc_cfg,
        model.method_cfg,
        model.mm_per_px,
        accepted=model.accepted,
    )
    rebuilt.sensitivity = dict(model.sensitivity)
    rebuilt.camera_profile = model.camera_profile
    rebuilt.calibration = model.calibration
    rebuilt.rules = list(model.rules)
    rebuilt.version = model.version + 1
    rebuilt.history = list(model.history)
    system().models.save(rebuilt, keep_previous=True, keep_side_data=True)
    return rebuilt


def _profile_values(model: QCModel) -> dict[str, Any]:
    """Return the complete portable recipe used by the browser Tuning Lab."""
    p = _payload(model)
    return {
        "work_width": p["localization"]["work_width"],
        "detection_blur": p["localization"]["detection_blur"],
        "rotation_search": p["localization"]["rotation_search"],
        "ecc_datum": p["localization"]["ecc_datum"],
        **p["method"],
    }


def _save_profile_to_config(slug: str, model: QCModel) -> bool:
    """Mirror the active part recipe into config.json with an atomic write."""
    cfg = system().cfg
    if not cfg.path:
        return False
    path = Path(cfg.path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    profiles = data.setdefault("tuning_profiles", {})
    profiles[slug] = _profile_values(model)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return True


def _apply_config_profile(slug: str, model: QCModel) -> QCModel:
    """Reload one part recipe from disk and apply it through the normal validation path."""
    cfg = AppConfig.load(system().cfg.path)
    values = cfg.tuning_profiles.get(slug)
    if not isinstance(values, dict):
        raise ValueError(f"No saved tuning profile for {slug!r} in config.json.")
    rebuild, _ = _set_values(model, values)
    if rebuild:
        model = _rebuild(model)
    else:
        model.save_meta()
    if system().model is not None and system().model.slug == slug:
        system()._set_model(model)
    return model

def _experiments_path(slug: str) -> Path:
    return Path(system().cfg.storage.models_dir).parent / "experiments" / f"{slug}.json"


def _read_experiments(slug: str) -> list[dict[str, Any]]:
    p = _experiments_path(slug)
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _write_experiments(slug: str, rows: list[dict[str, Any]]) -> None:
    p = _experiments_path(slug)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(rows[-100:], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(p)


@bp.before_request
def require_pin() -> ResponseReturnValue | None:
    if not auth().unlocked(request):
        return jsonify({"ok": False, "error": "Setup area is locked – enter the setup PIN."}), 403
    return None


@bp.get("/models/<slug>/tuning")
def tuning_get(slug: str) -> ResponseReturnValue:
    return jsonify({"ok": True, "tuning": _payload(_model(slug)), "experiments": _read_experiments(slug)})


@bp.post("/models/<slug>/tuning")
def tuning_set(slug: str) -> ResponseReturnValue:
    sys_ = system()
    d = body()
    save_to_config = bool(d.pop("save_to_config", False))
    with sys_.lock:
        sys_._require_idle()
        model = _model(slug)
        rebuild, changed = _set_values(model, d)
        if rebuild:
            model = _rebuild(model)
        else:
            model.save_meta()
        if sys_.model is not None and sys_.model.slug == slug:
            sys_._set_model(model)
        saved = _save_profile_to_config(slug, model) if save_to_config else False
        if save_to_config and not saved:
            raise ValueError("No config.json is loaded; the recipe can only be applied live.")
    restarted = False
    verified = False
    if save_to_config:
        disk_cfg = AppConfig.load(sys_.cfg.path)
        profile = disk_cfg.tuning_profiles.get(slug)
        verified = isinstance(profile, dict) and profile == _profile_values(model)
        if not verified:
            raise ValueError("config.json verification failed: the saved tuning recipe does not match.")
        with sys_.lock:
            model = _apply_config_profile(slug, model)
            sys_.restart_camera_from_config()
        restarted = True
    if changed:
        sys_.log(
            "info",
            f"Tuning {'saved and verified' if save_to_config else 'applied'} for “{model.name}”: {', '.join(changed)}",
        )
    return ok(
        tuning=_payload(model),
        rebuilt=rebuild,
        changed=changed,
        saved=save_to_config,
        verified=verified,
        camera_restarted=restarted,
    )

@bp.post("/models/<slug>/tuning/config-reload")
def tuning_config_reload(slug: str) -> ResponseReturnValue:
    sys_ = system()
    with sys_.lock:
        sys_._require_idle()
        model = _model(slug)
        model = _apply_config_profile(slug, model)
        sys_.restart_camera_from_config()
    return ok(tuning=_payload(model), verified=True, camera_restarted=True)


@bp.post("/models/<slug>/tuning/experiment")
def experiment_save(slug: str) -> ResponseReturnValue:
    model = _model(slug)
    d = body()
    note = str(d.get("note", "")).strip()[:240]
    rows = _read_experiments(slug)
    row = {
        "id": len(rows) + 1,
        "time": datetime.now().isoformat(timespec="seconds"),
        "note": note,
        "settings": _payload(model),
        "results": {
            "tp": d.get("tp"),
            "tn": d.get("tn"),
            "fp": d.get("fp"),
            "fn": d.get("fn"),
            "runtime_ms": d.get("runtime_ms"),
            "comment": str(d.get("comment", "")).strip()[:500],
        },
    }
    rows.append(row)
    _write_experiments(slug, rows)
    return ok(experiment=row, experiments=rows)


@bp.delete("/models/<slug>/tuning/experiment/<int:exp_id>")
def experiment_delete(slug: str, exp_id: int) -> ResponseReturnValue:
    rows = _read_experiments(slug)
    rows = [r for r in rows if int(r.get("id", -1)) != exp_id]
    _write_experiments(slug, rows)
    return ok(experiments=rows)

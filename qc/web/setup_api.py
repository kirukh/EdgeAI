"""Setup level (PIN).

Sensitivity, training report, model updates (continuous improvement), delete models, per-part
tuning, focus assistant, counters, archives, simulator. Every route of this blueprint requires an
unlocked setup session.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Blueprint, abort, jsonify, request, send_file
from flask.typing import ResponseReturnValue

from .. import archive as qa
from .. import tuning
from ..learning import PENDING, LearningStore
from ..model import QCModel
from .operator_api import auth, body, ok, system

bp = Blueprint("setup", __name__, url_prefix="/api")


@bp.before_request
def require_pin() -> ResponseReturnValue | None:
    """Every setup route needs an unlocked setup session."""
    if not auth().unlocked(request):
        return jsonify({"ok": False, "error": "Setup area is locked – enter the setup PIN."}), 403
    return None


@bp.get("/models/<slug>")
def model_detail(slug: str) -> ResponseReturnValue:
    """Training report and warnings of a part type."""
    path = system().models.find(slug)
    if path is None:
        return abort(404)
    m = QCModel.load(path)
    return jsonify({**m.summary(), "report": m.report, "warnings": m.warnings()})


@bp.post("/models/<slug>/sensitivity")
def model_sensitivity(slug: str) -> ResponseReturnValue:
    """Sets the sensitivity per method."""
    return ok(sensitivity=system().set_sensitivity(slug, body()))


@bp.post("/models/<slug>/update")
def model_update(slug: str) -> ResponseReturnValue:
    """Learns the waiting accepted parts now (model update in the background)."""
    system().improve.update_now(slug)
    return ok()


@bp.post("/models/<slug>/undo")
def model_undo(slug: str) -> ResponseReturnValue:
    """Undo of the last model update."""
    system().improve.undo(slug)
    return ok()


@bp.get("/models/<slug>/waiting")
def waiting(slug: str) -> ResponseReturnValue:
    """Accepted parts waiting for the next update."""
    return jsonify(system().improve.waiting(slug))


@bp.get("/models/<slug>/waiting/<name>.png")
def waiting_image(slug: str, name: str) -> ResponseReturnValue:
    """Image of a waiting accepted part."""
    path = system().models.find(slug)
    img = LearningStore(path).image_path(PENDING, name) if path is not None else None
    if img is None:
        return abort(404)
    return send_file(img, mimetype="image/png")


@bp.delete("/models/<slug>/waiting/<name>")
def waiting_discard(slug: str, name: str) -> ResponseReturnValue:
    """Discards a waiting accepted part (accepted by mistake)."""
    system().improve.discard(slug, name)
    return ok()


@bp.delete("/models/<slug>")
def model_delete(slug: str) -> ResponseReturnValue:
    """Deletes a part type."""
    system().delete_model(slug)
    return ok()


@bp.post("/belt-axis")
def belt_axis() -> ResponseReturnValue:
    """Belt direction in the camera image (camera turned by 90°)."""
    system().set_belt_axis(str(body().get("axis", "")))
    return ok()


@bp.post("/camera-fps")
def camera_fps() -> ResponseReturnValue:
    """Sets the camera's target FPS live; ``save_to_config`` also stores it in config.json."""
    d = body()
    result = system().set_fps(d.get("fps"), bool(d.get("save_to_config")))
    return ok(fps=system().cfg.camera.fps, **result)


@bp.post("/trigger-mode")
def trigger_mode() -> ResponseReturnValue:
    """When the picture is taken: while the part passes, or when it rests in the centre."""
    system().set_trigger_mode(str(body().get("mode", "")))
    return ok()


@bp.post("/calibration/<action>")
def calibration(action: str) -> ResponseReturnValue:
    """Camera calibration step: view (board picture), lens, scale, flat, remove."""
    d = body()
    kw: dict[str, Any] = {}
    if action in ("lens", "scale"):
        try:
            kw["square_mm"] = float(d.get("square_mm", 25.0))
        except (TypeError, ValueError):
            raise ValueError("Square size must be a number (mm).") from None
        if not 2.0 <= kw["square_mm"] <= 200.0:
            raise ValueError(
                "Square size must be between 2 and 200 mm – measure one square of the print."
            )
    if action == "remove":
        kw["what"] = str(d.get("what", "all"))
    return ok(calibration=system().calibration(action, **kw))


@bp.post("/parts/<int:part_id>/mark")
def part_mark(part_id: int) -> ResponseReturnValue:
    """A defect marked by hand: {"box": [x, y, w, h] in the picture, "label": "edge too long"}."""
    d = body()
    try:
        box = [float(v) for v in d.get("box", [])]
    except (TypeError, ValueError):
        raise ValueError("Box must be four numbers.") from None
    return ok(rule=system().mark_defect(part_id, box, str(d.get("label", ""))))


@bp.delete("/models/<slug>/rules/<int:index>")
def rule_delete(slug: str, index: int) -> ResponseReturnValue:
    """Removes a hand-marked defect type."""
    system().delete_defect_rule(slug, index)
    return ok()


@bp.post("/focus")
def focus() -> ResponseReturnValue:
    """Focus assistant on/off."""
    system().set_focus_assist(bool(body().get("on")))
    return ok()


@bp.post("/counters/reset")
def reset() -> ResponseReturnValue:
    """Resets the counters."""
    system().reset_counts()
    return ok()


@bp.delete("/archives/<name>")
def archive_delete(name: str) -> ResponseReturnValue:
    """Deletes an archive."""
    try:
        qa.delete_archive(system().cfg.storage.archive_dir, name)
    except qa.ArchiveError:
        abort(404)
    system().log("info", f"Archive {name} deleted.")
    return ok()


@bp.post("/sim")
def sim() -> ResponseReturnValue:
    """Simulator settings."""
    d = body()
    rate = d.get("defect_rate")
    system().set_sim(
        d.get("lighting"),
        float(rate) if rate is not None else None,
        d.get("part_type"),
        d.get("any_angle"),
    )
    return ok()


# ---------------------------------------------------------------- per-part tuning (Tuning Lab)
def _experiments_dir() -> Path:
    return Path(system().cfg.storage.models_dir).parent / "experiments"


@bp.get("/models/<slug>/tuning")
def tuning_get(slug: str) -> ResponseReturnValue:
    """Tunable settings of a part type and its experiment log."""
    model = system().get_model(slug)
    return ok(
        tuning=tuning.payload(model), experiments=tuning.read_experiments(_experiments_dir(), slug)
    )


@bp.post("/models/<slug>/tuning")
def tuning_set(slug: str) -> ResponseReturnValue:
    """Changes settings of a part type.

    ``save_to_config`` also stores the recipe in config.json.
    """
    values = body()
    save = bool(values.pop("save_to_config", False))
    model, retrained, changed = system().tune_model(slug, values, save)
    return ok(tuning=tuning.payload(model), rebuilt=retrained, changed=changed, saved=save)


@bp.post("/models/<slug>/tuning/config-reload")
def tuning_config_reload(slug: str) -> ResponseReturnValue:
    """Applies the recipe of the part type that is stored in config.json."""
    model, retrained, changed = system().apply_saved_tuning(slug)
    return ok(tuning=tuning.payload(model), rebuilt=retrained, changed=changed)


@bp.post("/models/<slug>/tuning/experiment")
def experiment_save(slug: str) -> ResponseReturnValue:
    """Stores a measured test run (TP/TN/FP/FN, run time, note) with the current settings."""
    d = body()
    results = {key: d.get(key) for key in ("tp", "tn", "fp", "fn", "runtime_ms")}
    results["comment"] = str(d.get("comment", "")).strip()[:500]
    note = str(d.get("note", "")).strip()[:240]
    rows = tuning.add_experiment(_experiments_dir(), system().get_model(slug), note, results)
    return ok(experiment=rows[-1], experiments=rows)

"""Systematic comparison of methods and image representations.

Answers the project question "Which combination of preprocessing, method and
lighting detects which defects most reliably?"

For every configuration the model is trained on good parts and measured on a
labelled test set:

* false alarm rate (good part → NOK, *false positive rate*)
* detection rate per defect type (defective part → NOK, *recall*)
* mean inspection time
"""

from __future__ import annotations

import csv
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .camera import IMAGE_EXT, read_image
from .config import LocalizationConfig, MethodConfig
from .model import QCModel, TrainingError


@dataclass
class EvalRow:
    """One configuration of the evaluation: false-alarm rate, detection rate (overall and per defect), time."""

    config: str
    fpr: float
    recall: float
    per_defect: dict[str, float] = field(default_factory=dict[str, Any])
    time_ms: float = 0.0
    note: str = ""


def default_grid(base: MethodConfig) -> list[tuple[str, MethodConfig]]:
    """Configurations compared by ``qc evaluate``: each method with several representations, plus combinations."""
    grid = [("geometry", replace(base, methods=["geometry"])), ("edge", replace(base, methods=["edge"]))]
    for r in ["norm", "gray", "clahe", "edges", "scharr", "canny", "binary", "lab_ab", "hsv_s"]:
        grid.append((f"diff[{r}]", replace(base, methods=["diff"], diff_representation=r)))

    # Controlled blur sweep for the reference-difference method. This is evaluation-only;
    # the production default remains unchanged in MethodConfig. Small defects can disappear
    # when the diff map is blurred too strongly.
    for blur in [1, 3, 5, 7]:
        grid.append(
            (
                f"diff[norm,blur={blur}]",
                replace(base, methods=["diff"], diff_representation="norm", diff_blur=blur),
            )
        )
    for r in ["norm", "edges", "scharr", "canny", "binary"]:
        grid.append((f"pca[{r}]", replace(base, methods=["pca"], pca_representation=r)))
    grid.append(("geometry + diff[norm]", replace(base, methods=["geometry", "diff"], diff_representation="norm")))
    grid.append(
        (
            "geometry + diff[norm] + pca[edges]",
            replace(base, methods=["geometry", "diff", "pca"], diff_representation="norm", pca_representation="edges"),
        )
    )
    grid.append(
        (
            "geometry + edge + diff[norm] + pca[edges]",
            replace(
                base,
                methods=["geometry", "edge", "diff", "pca"],
                diff_representation="norm",
                pca_representation="edges",
            ),
        )
    )
    return grid


def load_labeled_folder(test_dir: str | Path) -> list[tuple[np.ndarray, str]]:
    """Expects ``ok/`` and ``nok/`` (optionally with one subfolder per defect type)."""
    items = []
    root = Path(test_dir)
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXT:
            continue
        rel = p.relative_to(root).parts
        if rel[0].lower() == "ok":
            label = "ok"
        elif rel[0].lower() == "nok":
            label = rel[1] if len(rel) > 2 else "nok"
        else:
            continue
        items.append((read_image(p), label))
    return items


def load_folder(folder: str | Path) -> list[np.ndarray]:
    """All images of a folder (recursively, sorted by name)."""
    return [read_image(p) for p in sorted(Path(folder).rglob("*")) if p.suffix.lower() in IMAGE_EXT]


def evaluate(
    train: list[np.ndarray],
    test: list[tuple[np.ndarray, str]],
    grid: list[tuple[str, MethodConfig]],
    loc: LocalizationConfig | None = None,
    progress: Callable[[str], object] | None = print,
) -> list[EvalRow]:
    """Trains every configuration of ``grid`` on ``train`` and measures it on the labelled ``test`` images."""
    loc = loc or LocalizationConfig()
    labels = sorted({lbl for _, lbl in test if lbl != "ok"})
    rows = []
    for name, mcfg in grid:
        try:
            model = QCModel.train(name, train, loc, mcfg)
        except TrainingError as e:
            rows.append(EvalRow(name, float("nan"), float("nan"), note=str(e)))
            continue
        hits: dict[str, list[bool]] = {lbl: [] for lbl in labels}
        fp, n_ok, times = 0, 0, []
        for frame, lbl in test:
            t0 = time.perf_counter()
            res = model.inspect(frame, visualize=False)
            times.append((time.perf_counter() - t0) * 1000)
            nok = res.status != "OK"
            if lbl == "ok":
                n_ok += 1
                fp += nok
            else:
                hits[lbl].append(nok)
        per = {lbl: float(np.mean(v)) if v else float("nan") for lbl, v in hits.items()}
        all_hits = [h for v in hits.values() for h in v]
        row = EvalRow(
            name, fp / max(1, n_ok), float(np.mean(all_hits)) if all_hits else float("nan"), per, float(np.mean(times))
        )
        rows.append(row)
        if progress:
            progress(f"  {name:38s} false alarms {row.fpr * 100:5.1f} %  detection {row.recall * 100:5.1f} %")
    return rows


def to_markdown(rows: list[EvalRow], title: str = "") -> str:
    """Evaluation table as Markdown."""
    labels = sorted({k for r in rows for k in r.per_defect})
    head = ["Configuration", "False alarms", "Detection (all)", *labels, "ms/part"]
    lines = [f"### {title}" if title else "", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def pct(v: float) -> str:
        return "–" if v != v else f"{v * 100:.0f} %"

    for r in rows:
        cells = (
            [r.config, pct(r.fpr), pct(r.recall)]
            + [pct(r.per_defect.get(k, float("nan"))) for k in labels]
            + [f"{r.time_ms:.0f}"]
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines).strip() + "\n"


def to_csv(rows: list[EvalRow], path: str | Path, extra: dict[str, Any] | None = None) -> None:
    """Appends the evaluation rows to a CSV file (header only for a new file)."""
    labels = sorted({k for r in rows for k in r.per_defect})
    path = Path(path)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        extra = extra or {}
        if new:
            w.writerow([*extra, "config", "fpr", "recall", *labels, "time_ms"])
        for r in rows:
            w.writerow(
                list(extra.values())
                + [r.config, r.fpr, r.recall]
                + [r.per_defect.get(k, "") for k in labels]
                + [r.time_ms]
            )


def synthetic_sets(
    part_type: str,
    lighting: str,
    n_train: int = 15,
    n_good: int = 40,
    n_per_defect: int = 10,
    seed: int = 0,
    any_angle: bool = False,
    motion_blur_px: int = 0,
    defocus_sigma: float = 0.0,
    glare_strength: float = 0.0,
) -> tuple[list[np.ndarray], list[tuple[np.ndarray, str]]]:
    """Synthetic training images (good parts) and labelled test images (``ok`` or the defect type)."""
    from . import synthetic as S

    rng = np.random.default_rng(seed)
    train = [
        S.compose(
            S.make_part(part_type, None, rng),
            S.random_pose(rng, any_angle=any_angle),
            lighting,
            rng=rng,
            motion_blur_px=motion_blur_px,
            defocus_sigma=defocus_sigma,
            glare_strength=glare_strength,
        )
        for _ in range(n_train)
    ]
    test = [
        (
            S.compose(
                S.make_part(part_type, None, rng),
                S.random_pose(rng, any_angle=any_angle),
                lighting,
                rng=rng,
                motion_blur_px=motion_blur_px,
                defocus_sigma=defocus_sigma,
                glare_strength=glare_strength,
            ),
            "ok",
        )
        for _ in range(n_good)
    ]
    for d in S.DEFECTS:
        test += [
            (
                S.compose(
                    S.make_part(part_type, d, rng),
                    S.random_pose(rng, any_angle=any_angle),
                    lighting,
                    rng=rng,
                    motion_blur_px=motion_blur_px,
                    defocus_sigma=defocus_sigma,
                    glare_strength=glare_strength,
                ),
                d,
            )
            for _ in range(n_per_defect)
        ]
    return train, test

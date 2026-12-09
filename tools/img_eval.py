"""Reproducible evaluation harness for the image-optimisation experiments (docs/image_optimization_plan.md).

Differences to ``qc evaluate`` (which stays unchanged):

* evaluates the *production* configuration (config defaults: geometry + diff[norm] + pca[edges], fusion)
* several seeds, split into a development set (used for every experiment) and a hold-out set
  (only used for the final confirmation – never to choose or tune a change)
* fixed, pre-declared camera conditions (noise, defocus, lighting drift) and a "subtle defects"
  variant – the nominal synthetic defects are detected ~100 %, so the binary rate alone cannot
  show whether a change helps or hurts
* threshold-free separation metrics per image (fused score, AUROC, recall at the largest OK score)
  in addition to the binary OK/NOK rates at the fixed thresholds
* every per-image result is stored, so two runs can be compared image by image (flips)

The generated images are a pure function of (part type, lighting, rotation mode, condition, seed).

Usage::

    python tools/img_eval.py run  --out docs/experiments/results/baseline_dev.json [--split dev|holdout]
        (summary → --out, per-image records → data/experiments/<same name>, git-ignored)
    python tools/img_eval.py compare docs/experiments/results/baseline_dev.json docs/experiments/results/x.json
    python tools/img_eval.py timing [--n 60]
    python tools/img_eval.py robust [--out x.json]   (phase 16: perturbed inspection images)
    python tools/img_eval.py limits [--out x.json]   (phase 17: detection curves per defect strength)
    python tools/img_eval.py teachin [--n 20]   (false exclusions of good references in clean teach-ins)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qc import synthetic as S
from qc.config import LocalizationConfig, MethodConfig
from qc.model import QCModel, standalone_levels

# (name, part type, lighting, any rotation)
SCENARIOS = [
    ("A_front", "A", "front", False),
    ("B_front", "B", "front", False),
    ("A_back", "A", "back", False),
    ("B_back", "B", "back", False),
    ("C_front_any", "C", "front", True),
    ("D_front_any", "D", "front", True),
]
CONDITIONS = ["nominal", "noise", "blur", "drift", "subtle"]
SEEDS = {"dev": [1, 2, 3], "holdout": [1001, 1002]}
N_TRAIN, N_GOOD, N_PER_DEFECT = 15, 40, 10


# ---------------------------------------------------------------- data
def _soften(part: S.PartInstance) -> None:
    """'subtle' condition: weaker surface defects (half the scratch contrast, smaller stains)."""
    for s in part.scratches:
        s["delta"] *= 0.5
    for s in part.stains:
        s["rx"] *= 0.6
        s["ry"] *= 0.6


def _camera(img: np.ndarray, cond: str, crng: np.random.Generator, test: bool) -> np.ndarray:
    """Camera conditions, applied after the simulator (which already adds 2.5 grey levels noise + 0.6 px blur).
    noise: +5 grey levels sensor noise (high gain), teach-in and inspection
    blur:  slight defocus (Gaussian σ = 1.0 px), teach-in and inspection
    drift: lighting 20 % darker during inspection only (teach-in nominal)"""
    if cond == "noise":
        return np.clip(img + crng.normal(0, 5.0, img.shape), 0, 255).astype(np.uint8)
    if cond == "blur":
        return cv2.GaussianBlur(img, (0, 0), 1.0)
    if cond == "drift" and test:
        return np.clip(img.astype(np.float32) * 0.8, 0, 255).astype(np.uint8)
    return img


def make_sets(part_type: str, lighting: str, any_angle: bool, cond: str, seed: int):
    rng = np.random.default_rng(seed)
    crng = np.random.default_rng(seed + 7919)

    def one(defect, test):
        part = S.make_part(part_type, defect, rng)
        if cond == "subtle":
            _soften(part)
        img = S.compose(part, S.random_pose(rng, any_angle=any_angle), lighting, rng=rng)
        return _camera(img, cond, crng, test)

    train = [one(None, False) for _ in range(N_TRAIN)]
    test = [(one(None, True), "ok") for _ in range(N_GOOD)]
    for d in S.DEFECTS:
        test += [(one(d, True), d) for _ in range(N_PER_DEFECT)]
    return train, test


# ---------------------------------------------------------------- scoring
def fused_score(scores: dict[str, float], cfg: MethodConfig) -> float:
    """Continuous form of model.decide(): NOK ⇔ fused ≥ 1.
    fusion: some method above its standalone level, or two methods ≥ 1 at the same time."""
    vals = sorted(scores.values())
    if cfg.decision == "or":
        return vals[-1] if vals else 0.0
    levels = standalone_levels(cfg)
    alone = max((s / levels.get(m, 1.0) for m, s in scores.items()), default=0.0)
    second = vals[-2] if len(vals) >= 2 else 0.0
    return max(alone, second)


def run_job(job: tuple) -> dict:
    cv2.setNumThreads(1)
    scen, pt, light, any_angle, cond, seed = job
    train, test = make_sets(pt, light, any_angle, cond, seed)
    loc, mcfg = LocalizationConfig(), MethodConfig()
    t0 = time.perf_counter()
    model = QCModel.train(scen, train, loc, mcfg)
    train_s = time.perf_counter() - t0
    recs = []
    for i, (frame, lbl) in enumerate(test):
        t = time.perf_counter()
        res = model.inspect(frame, visualize=False)
        ms = (time.perf_counter() - t) * 1000
        sc = {r.method: float(r.score) for r in res.method_results}
        recs.append(
            {
                "id": f"{scen}|{cond}|{seed}|{i}",
                "label": lbl,
                "status": res.status,
                "scores": {k: round(v, 5) for k, v in sc.items()},
                "fused": round(fused_score(sc, mcfg), 5) if sc else None,
                "ms": round(ms, 2),
            }
        )
    return {
        "scenario": scen,
        "condition": cond,
        "seed": seed,
        "train_s": round(train_s, 3),
        "excluded": len(model.report.get("references_excluded", [])),
        "records": recs,
    }


# ---------------------------------------------------------------- metrics
def auroc(neg: list[float], pos: list[float]) -> float:
    if not neg or not pos:
        return float("nan")
    neg_a, pos_a = np.asarray(neg), np.asarray(pos)
    gt = (pos_a[:, None] > neg_a[None, :]).sum() + 0.5 * (pos_a[:, None] == neg_a[None, :]).sum()
    return float(gt / (len(pos_a) * len(neg_a)))


def summarize(records: list[dict]) -> dict:
    ok = [r for r in records if r["label"] == "ok"]
    nok = [r for r in records if r["label"] != "ok"]
    no_part = sum(r["status"] == "NO_PART" for r in records)
    fp = sum(r["status"] != "OK" for r in ok)
    fn = sum(r["status"] == "OK" for r in nok)
    f = lambda rs: [r["fused"] if r["fused"] is not None else 99.0 for r in rs]  # noqa: E731
    ok_f, nok_f = f(ok), f(nok)
    max_ok = max(ok_f) if ok_f else 0.0
    per_def = {}
    for d in S.DEFECTS:
        rs = [r for r in nok if r["label"] == d]
        if rs:
            per_def[d] = {
                "n": len(rs),
                "fn": sum(r["status"] == "OK" for r in rs),
                "median_fused": round(float(np.median(f(rs))), 3),
                "min_fused": round(float(min(f(rs))), 3),
            }
    methods = sorted({m for r in records for m in r["scores"]})
    per_method_auc = {
        m: round(auroc([r["scores"].get(m, 0) for r in ok], [r["scores"].get(m, 0) for r in nok]), 4) for m in methods
    }
    return {
        "n_ok": len(ok),
        "n_nok": len(nok),
        "no_part": no_part,
        "fp": fp,
        "fn": fn,
        "tp": len(nok) - fn,
        "tn": len(ok) - fp,
        "accuracy": round((len(ok) - fp + len(nok) - fn) / max(1, len(records)), 4),
        "precision": round((len(nok) - fn) / max(1, len(nok) - fn + fp), 4),
        "recall": round((len(nok) - fn) / max(1, len(nok)), 4),
        "fpr": round(fp / max(1, len(ok)), 4),
        "fnr": round(fn / max(1, len(nok)), 4),
        "auroc_fused": round(auroc(ok_f, nok_f), 4),
        "recall_at_max_ok": round(float(np.mean([v > max_ok for v in nok_f])), 4) if nok_f else float("nan"),
        "ok_fused_p95": round(float(np.percentile(ok_f, 95)), 3) if ok_f else None,
        "ok_fused_max": round(max_ok, 3),
        "per_defect": per_def,
        "per_method_auroc": per_method_auc,
        "ms_mean": round(float(np.mean([r["ms"] for r in records])), 2),
    }


def aggregate(runs: list[dict]) -> dict:
    out: dict = {"by_condition": {}, "by_scenario_condition": {}}
    for cond in CONDITIONS:
        recs = [r for run in runs if run["condition"] == cond for r in run["records"]]
        if recs:
            out["by_condition"][cond] = summarize(recs)
    for run_key in sorted({(r["scenario"], r["condition"]) for r in runs}):
        recs = [r for run in runs if (run["scenario"], run["condition"]) == run_key for r in run["records"]]
        out["by_scenario_condition"]["/".join(run_key)] = summarize(recs)
    allrecs = [r for run in runs for r in run["records"]]
    out["total"] = summarize(allrecs)
    out["train_s_mean"] = round(float(np.mean([r["train_s"] for r in runs])), 3)
    out["references_excluded"] = int(sum(r["excluded"] for r in runs))
    return out


# ---------------------------------------------------------------- commands
def cmd_run(args) -> None:
    seeds = SEEDS[args.split]
    conds = args.conditions.split(",") if args.conditions else CONDITIONS
    scens = [s for s in SCENARIOS if not args.scenarios or s[0] in args.scenarios.split(",")]
    jobs = [(*s, c, seed) for s in scens for c in conds for seed in seeds]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        runs = list(ex.map(run_job, jobs))
    agg = aggregate(runs)
    result = {"split": args.split, "label": args.label, "seconds": round(time.time() - t0, 1), "summary": agg}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")  # summary (committed)
    full = Path(args.records_dir) / out.name
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(json.dumps(result | {"runs": runs}), encoding="utf-8")  # per-image records (not committed)
    print_summary(agg)
    print(f"\n{len(jobs)} runs in {time.time() - t0:.0f} s → {out} (records: {full})")


def print_summary(agg: dict) -> None:
    cols = (
        ("FP", 4),
        ("FN", 4),
        ("Acc", 6),
        ("Prec", 6),
        ("Recall", 6),
        ("FPR", 6),
        ("FNR", 6),
        ("AUROC", 7),
        ("R@maxOK", 8),
        ("OKp95", 6),
        ("ms", 6),
    )
    hdr = f"{'condition':10s} " + " ".join(f"{c:>{w}s}" for c, w in cols)
    print(hdr)
    for c, s in [*agg["by_condition"].items(), ("TOTAL", agg["total"])]:
        print(
            f"{c:10s} {s['fp']:4d} {s['fn']:4d} {s['accuracy']:6.3f} {s['precision']:6.3f} {s['recall']:6.3f} "
            f"{s['fpr']:6.3f} {s['fnr']:6.3f} {s['auroc_fused']:7.4f} "
            f"{s['recall_at_max_ok']:8.4f} {s['ok_fused_p95']:6.3f} {s['ms_mean']:6.1f}"
        )
    print(
        "\nFN per defect (all conditions): "
        + ", ".join(f"{d}={v['fn']}/{v['n']}" for d, v in agg["total"]["per_defect"].items())
    )


def _load(p: str) -> dict:
    """Summary file; the per-image records are taken from data/experiments/<same name> if present."""
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    full = Path("data/experiments") / Path(p).name
    if "runs" not in d and full.exists():
        d = json.loads(full.read_text(encoding="utf-8"))
    if "runs" in d:  # recompute → summaries written by older harness versions get the current metrics
        d["summary"] = aggregate(d["runs"])
    return d


def cmd_compare(args) -> None:
    a, b = _load(args.base), _load(args.new)
    sa, sb = a["summary"], b["summary"]
    keys = [
        ("fp", "d"),
        ("fn", "d"),
        ("recall", ".4f"),
        ("precision", ".4f"),
        ("accuracy", ".4f"),
        ("auroc_fused", ".4f"),
        ("recall_at_max_ok", ".4f"),
        ("ok_fused_p95", ".3f"),
        ("ms_mean", ".1f"),
    ]
    print(f"{'group':28s} " + " ".join(f"{k:>22s}" for k, _ in keys))
    groups = [*sa["by_condition"], "TOTAL"]
    if args.detail:
        groups = [*sa["by_scenario_condition"], *groups]
    for g in groups:
        x = sa["total"] if g == "TOTAL" else sa["by_condition"].get(g) or sa["by_scenario_condition"].get(g)
        y = sb["total"] if g == "TOTAL" else sb["by_condition"].get(g) or sb["by_scenario_condition"].get(g)
        if x is None or y is None:
            continue
        cells = []
        for k, fmt in keys:
            cells.append(f"{format(x[k], fmt):>9s}→{format(y[k], fmt):<9s}{'':>3s}")
        print(f"{g:28s} " + " ".join(cells))
    print("\nper defect (all conditions): FN base→new, median fused base→new, min fused base→new")
    for d in sa["total"]["per_defect"]:
        x, y = sa["total"]["per_defect"][d], sb["total"]["per_defect"][d]
        print(
            f"  {d:9s} FN {x['fn']:3d}→{y['fn']:<3d}  median {x['median_fused']:7.3f}→{y['median_fused']:<7.3f}"
            f"  min {x['min_fused']:7.3f}→{y['min_fused']:<7.3f}"
        )
    print(
        "\nper-method AUROC (all):",
        {
            m: f"{sa['total']['per_method_auroc'][m]}→{sb['total']['per_method_auroc'].get(m)}"
            for m in sa["total"]["per_method_auroc"]
        },
    )
    print(
        f"train time mean {sa['train_s_mean']}→{sb['train_s_mean']} s, "
        f"references excluded {sa['references_excluded']}→{sb['references_excluded']}"
    )
    if "runs" in a and "runs" in b:
        ra = {r["id"]: r for run in a["runs"] for r in run["records"]}
        rb = {r["id"]: r for run in b["runs"] for r in run["records"]}
        flips = [(i, ra[i], rb[i]) for i in ra if i in rb and (ra[i]["status"] == "OK") != (rb[i]["status"] == "OK")]
        good = [f for f in flips if (f[1]["label"] == "ok") == (f[2]["status"] == "OK")]
        bad = [f for f in flips if f not in good]
        print(f"\nflips: {len(good)} improved, {len(bad)} worsened")
        if args.md:
            write_report(args.md, args.title or Path(args.new).stem, a, b, (len(good), len(bad)))
        for i, x, y in bad[:30]:
            print(f"  WORSE  {i:34s} {x['label']:9s} {x['status']}→{y['status']}  fused {x['fused']}→{y['fused']}")
        for i, x, y in good[:30]:
            print(f"  better {i:34s} {x['label']:9s} {x['status']}→{y['status']}  fused {x['fused']}→{y['fused']}")


def _teach_job(job: tuple) -> tuple[str, int, int]:
    cv2.setNumThreads(1)
    scen, pt, light, any_angle, seed = job
    rng = np.random.default_rng(seed)
    train = [
        S.compose(S.make_part(pt, None, rng), S.random_pose(rng, any_angle=any_angle), light, rng=rng)
        for _ in range(N_TRAIN)
    ]
    model = QCModel.train(scen, train, LocalizationConfig(), MethodConfig())
    return scen, len(model.report["references_excluded"]), len(model.report["references_suspect"])


def write_report(path: str, title: str, a: dict, b: dict, flips: tuple[int, int] | None) -> None:
    """Markdown comparison report (docs/evaluation_runs/<ID>.md)."""
    sa, sb = a["summary"], b["summary"]
    rows = [
        ("Recall", "recall", 100, "%"),
        ("Precision", "precision", 100, "%"),
        ("Accuracy", "accuracy", 100, "%"),
        ("FPR", "fpr", 100, "%"),
        ("FNR", "fnr", 100, "%"),
        ("FP", "fp", 1, ""),
        ("FN", "fn", 1, ""),
        ("AUROC (fused score)", "auroc_fused", 1, ""),
        ("Recall at max. good score", "recall_at_max_ok", 100, "%"),
        ("Good parts, fused score p95", "ok_fused_p95", 1, ""),
        ("ms/part (parallel run, indicative)", "ms_mean", 1, ""),
    ]
    out = [
        f"# {title}",
        "",
        f"Baseline: `{a.get('label', '')}` · New: `{b.get('label', '')}` · split `{b.get('split')}`",
        "",
    ]
    out += ["| Metric | Baseline | New | Δ |", "|---|---|---|---|"]
    for name, k, f, u in rows:
        x, y = sa["total"][k] * f, sb["total"][k] * f
        out.append(f"| {name} | {x:.4g}{u} | {y:.4g}{u} | {y - x:+.4g}{u} |")
    out += ["", "| Condition | FP | FN | Recall |", "|---|---|---|---|"]
    for c in sa["by_condition"]:
        x, y = sa["by_condition"][c], sb["by_condition"][c]
        out.append(f"| {c} | {x['fp']}→{y['fp']} | {x['fn']}→{y['fn']} | {x['recall']:.4f}→{y['recall']:.4f} |")
    out += ["", "| Defect type | FN | Detection | median score |", "|---|---|---|---|"]
    for d, x in sa["total"]["per_defect"].items():
        y = sb["total"]["per_defect"][d]
        out.append(
            f"| {d} | {x['fn']}→{y['fn']} | {1 - x['fn'] / x['n']:.1%}→{1 - y['fn'] / y['n']:.1%} | "
            f"{x['median_fused']}→{y['median_fused']} |"
        )
    if flips:
        out += ["", f"Image flips: {flips[0]} improved, {flips[1]} worsened."]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"report → {path}")


def cmd_teachin(args) -> None:
    """Clean teach-ins only (good parts): how often is a GOOD reference excluded or reported as suspect?"""
    jobs = [(*s, seed) for s in SCENARIOS for seed in range(2000, 2000 + args.n)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(_teach_job, jobs))
    tot_x = tot_s = 0
    for scen, *_ in SCENARIOS:
        rr = [r for r in res if r[0] == scen]
        x, s = sum(r[1] > 0 for r in rr), sum(r[2] > 0 for r in rr)
        tot_x, tot_s = tot_x + x, tot_s + s
        print(f"{scen:14s} teach-ins with a good reference excluded {x}/{len(rr)}, with suspects {s}/{len(rr)}")
    print(f"{'total':14s} excluded {tot_x}/{len(res)}, suspects {tot_s}/{len(res)}")


# ---------------------------------------------------------------- robustness (plan phase 16) and detection limits (17)
PERTURB = {
    "none": lambda f: f,
    "bright-20%": lambda f: np.clip(f * 0.8, 0, 255),
    "bright-10%": lambda f: np.clip(f * 0.9, 0, 255),
    "bright+10%": lambda f: np.clip(f * 1.1, 0, 255),
    "bright+20%": lambda f: np.clip(f * 1.2, 0, 255),
    "contrast-15%": lambda f: np.clip((f - f.mean()) * 0.85 + f.mean(), 0, 255),
    "contrast+15%": lambda f: np.clip((f - f.mean()) * 1.15 + f.mean(), 0, 255),
    "blur0.8": lambda f: cv2.GaussianBlur(f, (0, 0), 0.8),
    "noise4": lambda f: np.clip(f + np.random.default_rng(int(f.sum()) % 2**31).normal(0, 4, f.shape), 0, 255),
    "scale97%": lambda f: _scale(f, 0.97),
    "scale98%": lambda f: _scale(f, 0.98),
    "scale99%": lambda f: _scale(f, 0.99),
    "scale101%": lambda f: _scale(f, 1.01),
    "scale102%": lambda f: _scale(f, 1.02),
    "scale103%": lambda f: _scale(f, 1.03),
    "gradient±15%": lambda f: np.clip(f * np.linspace(0.85, 1.15, f.shape[1])[None, :, None], 0, 255),
}


def _scale(f: np.ndarray, k: float) -> np.ndarray:
    h, w = f.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 0, k)
    return cv2.warpAffine(f, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _robust_job(job: tuple) -> list[tuple]:
    cv2.setNumThreads(1)
    scen, pt, light, any_angle, seed = job
    train, test = make_sets(pt, light, any_angle, "nominal", seed)
    model = QCModel.train(scen, train, LocalizationConfig(), MethodConfig())
    out = []
    for name, fn in PERTURB.items():
        for frame, lbl in test:
            img = fn(frame.astype(np.float32)).astype(np.uint8)
            out.append((name, scen, lbl, model.inspect(img, visualize=False).status))
    return out


def cmd_robust(args) -> None:
    """Teach-in at nominal conditions, inspection under perturbed images (dev seeds)."""
    jobs = [(*s, seed) for s in SCENARIOS for seed in SEEDS["dev"]]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = [r for rs in ex.map(_robust_job, jobs) for r in rs]
    front = {s[0] for s in SCENARIOS if s[2] == "front"}
    table = {}
    print(f"{'perturbation':14s} {'FP':>5s} {'FN':>5s} {'FN geom.':>8s} {'FN surf.(front)':>15s}")
    for name in PERTURB:
        rr = [r for r in res if r[0] == name]
        fp = sum(r[2] == "ok" and r[3] != "OK" for r in rr)
        fn = sum(r[2] != "ok" and r[3] == "OK" for r in rr)
        fng = sum(r[2] not in ("ok", "scratch", "stain") and r[3] == "OK" for r in rr)
        fns = sum(r[2] in ("scratch", "stain") and r[1] in front and r[3] == "OK" for r in rr)
        table[name] = {"fp": fp, "fn": fn, "fn_geometry": fng, "fn_surface_front": fns, "n": len(rr)}
        print(f"{name:14s} {fp:5d} {fn:5d} {fng:8d} {fns:15d}")
    if args.out:
        Path(args.out).write_text(json.dumps(table, indent=1), encoding="utf-8")


LIMIT_LEVELS = {
    "scratch_contrast": [0.15, 0.25, 0.35, 0.5, 0.75, 1.0],  # × nominal scratch contrast (60/70 grey levels)
    "position_px": [2, 3, 4, 5, 6, 8, 10],  # hole offset in px (tolerance minimum 6 px)
    "diameter_pct": [2, 4, 6, 8, 10, 15],  # hole diameter change in % (tolerance minimum 10 %)
    "part_size_pct": [0.5, 1, 1.5, 2, 3, 5],  # whole part (outline + holes) larger/smaller in %
}


def _limit_part(kind: str, level: float, pt: str, rng: np.random.Generator) -> S.PartInstance:
    if kind == "scratch_contrast":
        part = S.make_part(pt, "scratch", rng)
        part.scratches[0]["delta"] *= level
        return part
    if kind == "part_size_pct":
        part = S.make_part(pt, None, rng)
        f = 1 + (level / 100) * (1 if rng.random() < 0.5 else -1)
        part.outline = part.outline * f
        for h in part.holes:
            for k in ("x", "y", "r", "w", "h"):
                if k in h:
                    h[k] *= f
        return part
    part = S.make_part(pt, None, rng)
    h = part.holes[int(rng.integers(len(part.holes)))]
    if kind == "position_px":
        a = rng.uniform(0, 2 * np.pi)
        h["x"] += level * np.cos(a)
        h["y"] += level * np.sin(a)
    else:
        f = 1 + (level / 100) * (1 if rng.random() < 0.5 else -1)
        for k in ("r", "w", "h"):
            if k in h:
                h[k] *= f
    return part


def _limit_job(job: tuple) -> list[tuple]:
    cv2.setNumThreads(1)
    scen, pt, light, any_angle, seed = job
    rng = np.random.default_rng(seed + 31337)
    train = [
        S.compose(S.make_part(pt, None, rng), S.random_pose(rng, any_angle=any_angle), light, rng=rng)
        for _ in range(N_TRAIN)
    ]
    model = QCModel.train(scen, train, LocalizationConfig(), MethodConfig())
    out = []
    for kind, levels in LIMIT_LEVELS.items():
        for lv in levels:
            for _ in range(10):
                img = S.compose(_limit_part(kind, lv, pt, rng), S.random_pose(rng, any_angle=any_angle), light, rng=rng)
                out.append((kind, lv, model.inspect(img, visualize=False).status != "OK"))
    return out


def cmd_limits(args) -> None:
    """Detection curves: share of parts rated NOK per defect strength (front-light scenarios, dev seeds)."""
    jobs = [(*s, seed) for s in SCENARIOS if s[2] == "front" for seed in SEEDS["dev"]]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = [r for rs in ex.map(_limit_job, jobs) for r in rs]
    table = {}
    for kind, levels in LIMIT_LEVELS.items():
        table[kind] = {
            str(lv): round(float(np.mean([r[2] for r in res if r[0] == kind and r[1] == lv])), 3) for lv in levels
        }
        print(f"{kind:17s} " + "  ".join(f"{lv}: {v:.0%}" for lv, v in table[kind].items()))
    if args.out:
        Path(args.out).write_text(json.dumps(table, indent=1), encoding="utf-8")


def cmd_timing(args) -> None:
    """Sequential timing (single process, default OpenCV threads) per processing stage + peak memory.

    Stages: alignment (detection, rotation search, ECC, rendering), each method, fusion. ``total`` = model.inspect.
    """
    import resource

    from qc.model import decide

    os.environ.pop("OMP_NUM_THREADS", None)
    stages = ["align", "geometry", "diff", "pca", "fusion", "total"]
    rows = []
    for scen, pt, light, any_angle in SCENARIOS:
        train, test = make_sets(pt, light, any_angle, "nominal", 1)
        model = QCModel.train(scen, train, LocalizationConfig(), MethodConfig())
        frames = [f for f, _ in test][: args.n]
        for f in frames[:3]:
            model.inspect(f, visualize=False)  # warm-up (caches)
        acc = dict.fromkeys(stages, 0.0)
        for f in frames:
            t = time.perf_counter()
            a = model.align(f)
            acc["align"] += time.perf_counter() - t
            res = []
            for k, m in model.methods.items():
                t = time.perf_counter()
                res.append(m.score(a, model.sensitivity.get(k, 1.0), model.mm_per_px))
                acc[k] += time.perf_counter() - t
            t = time.perf_counter()
            decide(res, model.method_cfg)
            acc["fusion"] += time.perf_counter() - t
            t = time.perf_counter()
            model.inspect(f, visualize=False)
            acc["total"] += time.perf_counter() - t
        rows.append((scen, {k: v * 1000 / len(frames) for k, v in acc.items()}))
    print(f"{'ms/part':14s} " + " ".join(f"{k:>9s}" for k in stages))
    for scen, v in rows:
        print(f"{scen:14s} " + " ".join(f"{v[k]:9.2f}" for k in stages))
    mean = {k: float(np.mean([v[k] for _, v in rows])) for k in stages}
    print(f"{'mean':14s} " + " ".join(f"{mean[k]:9.2f}" for k in stages))
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--split", default="dev", choices=list(SEEDS))
    r.add_argument("--label", default="")
    r.add_argument("--conditions", default="")
    r.add_argument("--scenarios", default="")
    r.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    r.add_argument("--records-dir", default="data/experiments", help="per-image records (git-ignored)")
    r.set_defaults(func=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("base")
    c.add_argument("new")
    c.add_argument("--detail", action="store_true")
    c.add_argument("--md", help="write a Markdown comparison report")
    c.add_argument("--title", default="")
    c.set_defaults(func=cmd_compare)
    ti = sub.add_parser("teachin")
    ti.add_argument("--n", type=int, default=20, help="teach-ins per scenario (seeds 2000…)")
    ti.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ti.set_defaults(func=cmd_teachin)
    for name, fn in (("robust", cmd_robust), ("limits", cmd_limits)):
        x = sub.add_parser(name)
        x.add_argument("--out")
        x.add_argument("--workers", type=int, default=os.cpu_count() or 2)
        x.set_defaults(func=fn)
    t = sub.add_parser("timing")
    t.add_argument("--n", type=int, default=60)
    t.set_defaults(func=cmd_timing)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

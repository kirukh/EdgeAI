# Image optimisation – baseline (immutable)

> Recorded once before the first pipeline change. **Do not edit or overwrite** – later states are compared against
> this file ([`image_optimization_experiments.md`](image_optimization_experiments.md)).

## State

| Item | Value |
|---|---|
| Commit (baseline code) | `3aebe50` ("new version"), branch `claude/wizardly-ramanujan-3c8ws8` |
| Python / OpenCV / NumPy / SciPy | 3.13.18 / 5.1.0 / 2.5.3 / 1.18.1 |
| Tools | pytest 8, ruff 0.16.9, mypy 2.3.1 |
| Machine | cloud container, Intel Xeon 2.1 GHz, 4 cores (not the Raspberry Pi – see "Limits") |
| Tests | 72 passed (157 s) |
| Lint | `ruff check` 0 findings |
| Types | `mypy` (config `python_version = 3.11`) aborts on the NumPy 2.5 stubs of this environment; with `--python-version 3.13`: 14 errors in 6 files (stub/version related, pre-existing) |

## Configuration (production defaults, `qc/config.py` = `config.example.json`)

* Localisation: Otsu + largest contour, `work_width` 640, full 360° rotation search, ECC refinement on the outline
  datum (half resolution), photometric normalisation (background 0, part 1).
* Methods: geometry + diff[`norm`] + pca[`edges`], decision `fusion` (geometry/diff alone ≥ 1, PCA alone ≥ 1.5, or
  two methods ≥ 1).
* Geometry: `hole_min_area_px` 40, `pos_tol_px` 6, `dia_tol_ratio` 0.10, `tol_sigma` 4, `rim_edge_threshold` 0.25,
  `shape_tol_ratio` 0.25, `outline_min_area_px` 80.
* Diff: `diff_z_threshold` 6, `diff_sigma_floor` 0.04, **`diff_blur` 5**, `diff_min_area_px` 30; 3 × 3 opening of
  the thresholded z-map.
* PCA: `pca_size` 96, `pca_variance` 0.95, `pca_margin` 1.5.
* Reference screening on (`screen_k` 5, `screen_max_ratio` 0.25). Multi-shot 3 shots, confirm margin 0.5.

## Camera settings

No camera hardware in the development environment. Images come from the built-in simulator (`qc/synthetic.py`,
640 × 480, front light or backlight, ±5 % lighting gain, 2.5 grey levels noise, 0.6 px blur). Production profile
for the Pi: `config.example.json` / `config.pi3_imx219.json` (fixed exposure 4000 µs, gain 1.0, locked white
balance).

## Test data (`tools/img_eval.py`, deterministic, generated from seeds)

| | Teach-in (Dataset A, good) | Test good (Dataset A) | Test defective (Dataset B) |
|---|---|---|---|
| per scenario × condition × seed | 15 | 40 | 80 (10 × 8 types) |
| development / validation (seeds 1–3) | 1 350 | 3 600 | 7 200 |
| final test (seeds 1001–1002, not used during optimisation) | 900 | 2 400 | 4 800 |

* Scenarios: part A front, B front, A backlight, B backlight, C (triangle) front any rotation, D (square) front any
  rotation; positions ±30 px, rotation ±8° (+ 180° flips) or 0–360°.
* Defect types: missing, blind (not drilled through), position (12–22 px), diameter (×0.7 / ×1.35), extra hole,
  scratch, stain, corner (damaged outline).
* Conditions (Dataset C, difficult cases): `nominal`; `noise` (+5 grey levels sensor noise); `blur` (defocus
  σ = 1 px); `drift` (lighting −20 % during inspection only); `subtle` (scratch contrast × 0.5, stain size × 0.6).
* Clean teach-in check: 120 teach-ins (6 scenarios × 20 seeds 2000–2019).

## Results (development seeds; `docs/experiments/results/baseline_dev.json`)

| Condition | TP | TN | FP | FN | Accuracy | Precision | Recall | FPR | FNR | AUROC fused | Recall @ max good score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nominal | 1296 | 720 | 0 | 144 | 0.9333 | 1.000 | 0.9000 | 0 | 0.1000 | 0.9587 | 0.9118 |
| noise | 1293 | 720 | 0 | 147 | 0.9319 | 1.000 | 0.8979 | 0 | 0.1021 | 0.9571 | 0.9104 |
| blur | 1279 | 720 | 0 | 161 | 0.9255 | 1.000 | 0.8882 | 0 | 0.1118 | 0.9574 | 0.9042 |
| drift | 1300 | 720 | 0 | 140 | 0.9352 | 1.000 | 0.9028 | 0 | 0.0972 | 0.9587 | 0.9111 |
| subtle | 1193 | 720 | 0 | 247 | 0.8856 | 1.000 | 0.8285 | 0 | 0.1715 | 0.9485 | 0.8313 |
| **total** | **6361** | **3600** | **0** | **839** | **0.9223** | **1.000** | **0.8835** | **0** | **0.1165** | **0.9561** | **0.8929** |

Detection per defect type (all conditions, n = 900 each): missing 100 %, blind 100 %, position 100 %, diameter 100 %,
extra 100 %, corner 100 %, **scratch 41.3 % (528 FN)**, **stain 65.4 % (311 FN)**. Of the 839 FN, 600 are scratches
and stains under backlight (physically almost invisible in the silhouette).

### Method scores (score ≥ 1 = method reports NOK)

| Method | AUROC | good parts p50 / p99 / max | detects (share of parts with score ≥ 1) |
|---|---|---|---|
| geometry | 0.8956 | 0.15 / 0.28 / 0.36 | missing, position, diameter, extra, corner 100 %; blind 94 %; scratch 0 %, stain 1 % |
| diff | 0.9486 | 0 / 0 / 0 | all geometry types 100 %; stain 65 %; scratch 40 % |
| pca | 0.9469 | 0.33 / 0.84 / 1.05 | geometry types 100 % (blind 83 %); scratch 28 %; stain 7 % |

### Run time and memory (sequential, `img_eval.py timing`, 40 parts × 6 scenarios)

| Stage | align | geometry | diff | pca | fusion | total |
|---|---|---|---|---|---|---|
| ms/part (mean) | 7.90 | 1.50 | 1.03 | 0.74 | 0.01 | 11.70 |

Peak RSS of the evaluation process (incl. all images of a scenario in memory): 472 MB. Repeated measurements of
identical code on this container vary by about ±10 %.

### Teach-in (reference screening)

Clean teach-ins with a good reference excluded: 2 / 120 (seed 2014, part B front and backlight, image comparison
63 px); with suspects (reported only): 8 / 120 (all PCA-only).

### Existing evaluation (`qc evaluate --synthetic`, seed 0)

See `docs/evaluation_synthetic.md` (unchanged): production combination 0 % false alarms, 100 % detection for parts
A/B front light, 76/75 % backlight.

## Limits of this baseline

* Synthetic images only; no real photos in the repository. Camera phase (focus, exposure, gain, lighting) and the
  Raspberry Pi measurements (phase 19) need the hardware and are not covered here.
* Times are from an x86 container; the Pi 3 is roughly 5–10× slower.

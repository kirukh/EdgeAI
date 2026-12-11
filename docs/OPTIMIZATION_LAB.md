# EdgeAI Optimization Lab

Branch: `claude/edgeai-optimization-2026-12-11`

This branch is a sandbox for aggressive but evidence-driven improvement of the inspection prototype. The production branch is not modified.

## Engineering principles

1. Image formation comes before algorithm complexity. Field of view, resolution, optics, focus, exposure and lighting determine how much defect information exists in the pixels.
2. Do not replace lost information with interpolation. Higher working resolution is useful only while the camera/optics contain the detail.
3. One controlled variable per experiment whenever practical.
4. Compare false alarms, missed defects, per-defect recall and runtime. A prettier heatmap is not evidence of a better inspection.
5. Keep the final test set separate from tuning data when real labelled parts become available.
6. Preserve the complementary methods: geometry, edge, difference and PCA.
7. Reject changes that improve synthetic accuracy but create worse behaviour under realistic blur, glare, lighting or alignment variation.
8. Hardware-dependent limits must be validated on the Raspberry Pi, not only on a desktop.

## Industry-oriented considerations

The current direction follows common machine-vision practice: stable illumination and image formation, suitable FOV/resolution, sharp edges for gauging, controlled exposure to limit motion blur, and a clear separation between acquisition, localization/alignment, measurement and decision logic.

For this project, the biggest remaining unknown is not the availability of another OpenCV filter. It is the quality and representativeness of the real labelled image set.

## Experiments

### IMG-002 – Localization blur
- Made localization blur configurable via `LocalizationConfig.detection_blur`.
- Production default remains 5 px.
- Valid values: 0 or odd kernels >= 3.
- CLI exposes the setting for controlled tests.

### IMG-003 – Difference-map blur
- Added evaluation variants for `diff[norm]` with blur 1/3/5/7.
- Production default remains 5.
- Decision is pending measured results.

### RES-001 – Working resolution
- Exposed working widths 640/800/960/1280 in the CLI.
- This allows a direct accuracy/runtime trade-off test without changing camera acquisition.
- No default increase is claimed yet; it should be selected from measurements, especially on the Raspberry Pi 3.

### SIM-001 – Realistic camera degradation
The synthetic generator now optionally models:
- horizontal motion blur
- defocus
- soft specular glare constrained to the part

Defaults are unchanged, so existing simulator behaviour is preserved. The CI optimization lab also runs a degraded-camera evaluation.

## Next targets

- edge profile representation and sub-pixel robustness
- hole diameter fitting vs segmentation
- geometry segmentation robustness
- photometric normalization under strong gradients/reflections
- PCA/difference representation selection
- fusion thresholds based on defect classes
- camera setup and image-quality gating
- operator UX and result explainability
- Raspberry Pi runtime/memory optimisation
- real labelled-part validation

## Important limitation

CI can validate code and synthetic regressions. It cannot prove real manufacturing performance. Real parts with real scratches, burrs, machining marks, tolerances, reflections and borderline defects remain the decisive test.


### IMG-004 – Scharr representation
- Added a Scharr gradient-magnitude representation alongside the existing Sobel representation.
- Added it to the systematic diff/PCA representation sweep.
- It is experimental; no production default was changed.

### UX-001 – Image-quality traceability
- Inspection CSV logs now include contrast, background level, aligned part area, sharpness and clipped-pixel percentage.
- These metrics were already calculated internally; the branch now preserves them in the inspection log and exposes them in result dictionaries.
- This is intended to make later false alarms/missed defects diagnosable instead of treating every error as an algorithm problem.


### UX-002 – Per-part Tuning Lab / recipe management
- Added a PIN-protected browser tuning area with a separate recipe for every taught part type.
- Runtime parameters can be changed and persisted without retraining: detection blur, diff blur/threshold/area, geometry tolerances, edge tolerances, PCA thresholds and method stand-alone levels.
- Learned representation changes (Diff/PCA representation and decision rule) automatically rebuild the selected recipe from its stored good references.
- Working resolution is intentionally protected on an existing model. A higher resolution cannot be reconstructed from already downsampled reference images; changing it therefore requires a fresh teach-in at the desired resolution.
- Added experiment snapshots with TP/TN/FP/FN, runtime and operator comments so real-part tuning can be compared quantitatively.
- The model folder remains the source of truth for the recipe, so per-part settings survive restart and model selection.
- The structure follows the industrial concept of part-specific recipes/variants rather than one global threshold set.


### Live configuration workflow

The Tuning Lab now separates three actions:

- **Apply live** — applies the selected recipe immediately to the running model; no web-page or process restart.
- **Save to config.json** — applies the recipe live and mirrors the complete per-part recipe into the tuning_profiles section of config.json.
- **Reload config.json live** — reads the current file again and applies the selected part recipe to the running model. This is useful when config.json was edited manually.

The model metadata remains the runtime source of truth. config.json is an explicit portable/operator configuration mirror, so an experiment can be copied or reviewed without changing the active model accidentally. Working resolution still requires a fresh teach-in.

### Camera FPS control

The Tuning Lab also exposes the camera target FPS. The live preview already shows the measured incoming frame rate; the Tuning Lab shows measured FPS together with the configured target. The target can be changed live (1–60 FPS) without restarting the web page. On supported sources the camera is reconfigured in place; the setting can optionally be persisted to `config.json`. Camera FPS changes are intentionally blocked while inspection/teach-in is active and should be tested against exposure time, motion blur, lighting and Raspberry Pi CPU load.

# Image failure catalogue

Known failure modes of the inspection, their suspected/confirmed cause and what was tried.
Experiments: [`image_optimization_experiments.md`](image_optimization_experiments.md).

## FAIL-001 – Thin scratches missed under front light

* **Problem.** Baseline: 228 of 450 front-light scratches missed across all conditions (nominal 3–9 of 30 per
  scenario; "subtle" half-contrast scratches: all). Diff scores of missed scratches 0.6–0.97 (close misses), subtle
  exactly 0.
* **Cause (confirmed by diagnosis).**
  1. The learned per-pixel spread of the diff method is at its floor (`diff_sigma_floor` 0.04) on 98 % of the
     part → the z-threshold acts as an absolute threshold of 0.24; smoothing only lowers the scratch peak.
  2. The 3 × 3 morphological opening after thresholding (`DiffMethod._clean`) removes regions thinner than 3 px:
     missed scratches have 100–230 px above the threshold, 0–30 px after the opening.
  3. Bilinear resampling in the alignment weakens thin lines a little.
* **Tried.** IMG-001 smoothing 5 → 3: KEEP (−22 FN). IMG-002 bicubic warp: REJECT (−7, +11 % time). IMG-004 no
  smoothing: REJECT (mixed; regions too thin for the opening). IMG-003/005 PCA resolution / edge pre-blur: REJECT.
  IMG-006 CLAHE: REJECT (+237 FN). IMG-007 unsharp mask: −36 FN but a teach-in side effect (FAIL-005) →
  INVESTIGATE; IMG-008 interior-only sharpening: KEEP (−33 FN). Front-light scratch FN 228 → 174.
* **Open.** Cause 2 is detection logic (post-processing of the binary deviation map), plan step 17 "Morphological
  Opening" – candidate for a later, separately reported experiment.

## FAIL-002 – Surface defects under backlight

* **Problem.** Scratches and stains under backlight: 100 % missed (600 FN of the baseline's 839).
* **Cause.** Backlight shows the silhouette; surface contrast in the simulation ≈ 9 grey levels on a dark part.
  Physical limit of the lighting, not of the image processing.
* **Decision.** Not a pre-processing target. Monitored for regressions. Recommendation: surface defects need front
  light (plan step 14, lighting) – or a second, front-lit image.

## FAIL-003 – Subtle stains

* **Problem.** "subtle" stains (60 % size) under front light: 2–3 of 30 missed per scenario.
* **Status.** Low priority; unchanged by IMG-001..007.

## FAIL-004 – A good reference excluded in a clean teach-in (pre-existing)

* **Problem.** In 2 of 120 clean teach-ins (seed 2014, part B, front and backlight) a good reference is excluded
  as "different in the image comparison (63 px)".
* **Status.** Present in the baseline code (identical before/after IMG-001). Teach-in logic, not pre-processing.
  Not yet analysed in depth; candidate for plan steps 25/26 (robust statistics / teach-in quality gate).

## FAIL-005 – Sharpening turns hole-edge scatter into deviations (IMG-007)

* **Problem.** Unsharp masking of the whole image → under backlight, the normal hole-position scatter of good parts
  (±0.5 px) produces deviations at hole edges; a good reference was excluded
  (`test_clean_teach_in_excludes_nothing[B-back]` fails; 1 / 120 additional exclusions in the teach-in check).
* **Cause.** Overshoot of the sharpening at full-contrast edges (backlight edge = 0 → 1 step).
* **Resolved by IMG-008** (sharpening only ≥ 3 px away from outline and holes): teach-in check back to the
  baseline (2 / 120), the screening test passes, 33 fewer FN.

# Final test – baseline vs. final (hold-out seeds 1001–1002, run once)

Baseline: `baseline (3aebe50)` · New: `final (IMG-001 + IMG-008)` · split `holdout`

| Metric | Baseline | New | Δ |
|---|---|---|---|
| Recall | 88.58% | 89.08% | +0.5% |
| Precision | 100% | 100% | +0% |
| Accuracy | 92.39% | 92.72% | +0.33% |
| FPR | 0% | 0% | +0% |
| FNR | 11.42% | 10.92% | -0.5% |
| FP | 0 | 0 | +0 |
| FN | 548 | 524 | -24 |
| AUROC (fused score) | 0.9609 | 0.961 | +0.0001 |
| Recall at max. good score | 88.75% | 89.17% | +0.42% |
| Good parts, fused score p95 | 0.415 | 0.415 | +0 |
| ms/part (parallel run, indicative) | 14.86 | 15.19 | +0.33 |

| Condition | FP | FN | Recall |
|---|---|---|---|
| nominal | 0→0 | 92→90 | 0.9042→0.9062 |
| noise | 0→0 | 93→89 | 0.9031→0.9073 |
| blur | 0→0 | 104→91 | 0.8917→0.9052 |
| drift | 0→0 | 94→90 | 0.9021→0.9062 |
| subtle | 0→0 | 165→164 | 0.8281→0.8292 |

| Defect type | FN | Detection | median score |
|---|---|---|---|
| missing | 0→0 | 100.0%→100.0% | 29.2→29.0 |
| blind | 0→0 | 100.0%→100.0% | 26.067→26.233 |
| position | 0→0 | 100.0%→100.0% | 19.583→19.317 |
| diameter | 0→0 | 100.0%→100.0% | 19.433→18.833 |
| extra | 0→0 | 100.0%→100.0% | 13.333→13.167 |
| scratch | 339→315 | 43.5%→47.5% | 0.698→0.74 |
| stain | 209→209 | 65.2%→65.2% | 11.567→11.617 |
| corner | 0→0 | 100.0%→100.0% | 22.233→21.7 |

Image flips: 24 improved, 0 worsened.

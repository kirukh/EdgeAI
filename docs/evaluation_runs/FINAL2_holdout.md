# Phase 2 final test (hold-out seeds): v2.2.0 → IMG-017 + IMG-018b

Baseline: `final (IMG-001 + IMG-008)` · New: `Phase 2 final (IMG-017 + IMG-018b)` · split `holdout`

| Metric | Baseline | New | Δ |
|---|---|---|---|
| Recall | 89.08% | 90.25% | +1.17% |
| Precision | 100% | 100% | +0% |
| Accuracy | 92.72% | 93.5% | +0.78% |
| FPR | 0% | 0% | +0% |
| FNR | 10.92% | 9.75% | -1.17% |
| FP | 0 | 0 | +0 |
| FN | 524 | 468 | -56 |
| AUROC (fused score) | 0.961 | 0.9615 | +0.0005 |
| Recall at max. good score | 89.17% | 90.29% | +1.12% |
| Good parts, fused score p95 | 0.415 | 0.415 | +0 |
| ms/part (parallel run, indicative) | 15.19 | 15.62 | +0.43 |

| Condition | FP | FN | Recall |
|---|---|---|---|
| nominal | 0→0 | 90→81 | 0.9062→0.9156 |
| noise | 0→0 | 89→81 | 0.9073→0.9156 |
| blur | 0→0 | 91→81 | 0.9052→0.9156 |
| drift | 0→0 | 90→81 | 0.9062→0.9156 |
| subtle | 0→0 | 164→144 | 0.8292→0.8500 |

| Defect type | FN | Detection | median score |
|---|---|---|---|
| missing | 0→0 | 100.0%→100.0% | 29.0→29.0 |
| blind | 0→0 | 100.0%→100.0% | 26.233→26.233 |
| position | 0→0 | 100.0%→100.0% | 19.317→19.317 |
| diameter | 0→0 | 100.0%→100.0% | 18.833→18.833 |
| extra | 0→0 | 100.0%→100.0% | 13.167→13.167 |
| scratch | 315→260 | 47.5%→56.7% | 0.74→3.3 |
| stain | 209→208 | 65.2%→65.3% | 11.617→11.667 |
| corner | 0→0 | 100.0%→100.0% | 21.7→20.917 |

Image flips: 56 improved, 0 worsened.

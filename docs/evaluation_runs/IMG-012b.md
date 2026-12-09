# IMG-012b (development seeds)

Baseline: `IMG-008 interior unsharp` · New: `IMG-012b unsharp amount 1.5` · split `dev`

| Metric | Baseline | New | Δ |
|---|---|---|---|
| Recall | 89.11% | 89.25% | +0.14% |
| Precision | 100% | 100% | +0% |
| Accuracy | 92.74% | 92.83% | +0.09% |
| FPR | 0% | 0% | +0% |
| FNR | 10.89% | 10.75% | -0.14% |
| FP | 0 | 0 | +0 |
| FN | 784 | 774 | -10 |
| AUROC (fused score) | 0.9562 | 0.9562 | +0 |
| Recall at max. good score | 89.85% | 89.86% | +0.01% |
| Good parts, fused score p95 | 0.4 | 0.4 | +0 |
| ms/part (parallel run, indicative) | 13.91 | 15.05 | +1.14 |

| Condition | FP | FN | Recall |
|---|---|---|---|
| nominal | 0→0 | 132→131 | 0.9083→0.9090 |
| noise | 0→0 | 136→136 | 0.9056→0.9056 |
| blur | 0→0 | 136→128 | 0.9056→0.9111 |
| drift | 0→0 | 133→132 | 0.9076→0.9083 |
| subtle | 0→0 | 247→247 | 0.8285→0.8285 |

| Defect type | FN | Detection | median score |
|---|---|---|---|
| missing | 0→0 | 100.0%→100.0% | 28.767→28.767 |
| blind | 0→0 | 100.0%→100.0% | 26.333→26.317 |
| position | 0→0 | 100.0%→100.0% | 19.4→19.4 |
| diameter | 0→0 | 100.0%→100.0% | 19.9→19.9 |
| extra | 0→0 | 100.0%→100.0% | 13.133→13.133 |
| scratch | 474→464 | 47.3%→48.4% | 0.8→0.897 |
| stain | 310→310 | 65.6%→65.6% | 10.467→10.483 |
| corner | 0→0 | 100.0%→100.0% | 22.933→22.933 |

Image flips: 14 improved, 4 worsened.

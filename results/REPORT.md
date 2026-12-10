# Results

n = 2000 nodes, 4 classes, average degree 10, features: 16-d Gaussian class means at SNR 0.35, split 20/20/60, 5 seeds.

## Graph families

| Graph | Max degree | Edge homophily | Tail exponent (MLE) | Nodes with degree ≤ 5 |
|---|---|---|---|---|
| sbm | 21 | 0.573 | 5.15 | 0.06 |
| geometric | 26 | 0.536 | 3.54 | 0.25 |
| pa_linear | 205 | 0.563 | 2.80 | 0.30 |
| pa_superlinear | 440 | 0.553 | 3.01 | 0.39 |

## Test accuracy (mean ± sd)

| Graph | mlp | gcn | sage | gin |
|---|---|---|---|---|
| sbm | 0.629 ± 0.032 | 0.861 ± 0.023 | 0.838 ± 0.025 | 0.839 ± 0.032 |
| geometric | 0.643 ± 0.050 | 0.684 ± 0.024 | 0.778 ± 0.043 | 0.627 ± 0.034 |
| pa_linear | 0.643 ± 0.033 | 0.828 ± 0.019 | 0.802 ± 0.021 | 0.670 ± 0.131 |
| pa_superlinear | 0.634 ± 0.019 | 0.816 ± 0.019 | 0.790 ± 0.021 | 0.491 ± 0.215 |

## Accuracy by degree tercile (low / mid / high)

| Graph | GCN | SAGE | GIN |
|---|---|---|---|
| sbm | 0.83 / 0.86 / 0.91 | 0.80 / 0.84 / 0.87 | 0.80 / 0.85 / 0.89 |
| geometric | 0.71 / 0.72 / 0.62 | 0.76 / 0.80 / 0.78 | 0.63 / 0.66 / 0.59 |
| pa_linear | 0.79 / 0.83 / 0.89 | 0.76 / 0.82 / 0.86 | 0.64 / 0.67 / 0.72 |
| pa_superlinear | 0.78 / 0.80 / 0.87 | 0.77 / 0.78 / 0.82 | 0.49 / 0.48 / 0.51 |

## Depth (test accuracy at 2 / 4 / 8 layers)

| Graph | GCN | SAGE |
|---|---|---|
| sbm | 0.87 / 0.83 / 0.24 | 0.85 / 0.88 / 0.25 |
| pa_linear | 0.82 / 0.72 / 0.24 | 0.80 / 0.83 / 0.25 |
| pa_superlinear | 0.81 / 0.73 / 0.28 | 0.80 / 0.82 / 0.25 |

## Homophily sweep (accuracy MLP / GCN / SAGE)

| Graph | h | Edge homophily | MLP | GCN | SAGE |
|---|---|---|---|---|---|
| sbm | 1 | 0.25 | 0.647 | 0.464 | 0.644 |
| sbm | 2 | 0.40 | 0.647 | 0.643 | 0.694 |
| sbm | 4 | 0.57 | 0.647 | 0.874 | 0.850 |
| sbm | 8 | 0.73 | 0.647 | 0.975 | 0.955 |
| pa_linear | 1 | 0.25 | 0.637 | 0.462 | 0.626 |
| pa_linear | 2 | 0.39 | 0.608 | 0.599 | 0.638 |
| pa_linear | 4 | 0.56 | 0.643 | 0.824 | 0.802 |
| pa_linear | 8 | 0.72 | 0.654 | 0.954 | 0.935 |

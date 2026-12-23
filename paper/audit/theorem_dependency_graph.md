# Theorem dependency graph

```mermaid
flowchart TD
  AD[Add/remove adjacency and norm bound] --> SEN[One block per depth and bounded sensitivity]
  SEN --> DP[Proposition 1 one-release DP]
  GN[Gaussian statistics and measured leaf block] --> CV[WLS covariance and two-pass marginals]
  CV --> MSE[Theorem 2 equal-budget error]
  MSE --> GAP[RQ1 statistic and rare-leaf diagnostics]
  CV --> SPECT[Balanced frontiers and contrast eigenspaces]
  SPECT --> ALLOC[Theorem 3 Gaussian allocation]
  ALLOC --> SWEEP[RQ2 split and MSE sweep]
  CV --> RAD[Simultaneous Gaussian noise radii]
  PROJ[Bounded features and projected means] --> RAD
  RAD --> AGR[Proposition 4 clean-score agreement]
  AGR --> CAL[RQ3 coverage and held-out calibration]
  DP --> SWEEP
```

The manuscript's theory figure diagrams the links. The clean-score result uses the reconciled covariance and does not require the balanced allocation theorem.


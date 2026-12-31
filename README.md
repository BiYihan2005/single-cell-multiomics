# Algorithms for Single-Cell Multi-Omics

**English** · [简体中文](README.zh-CN.md)

What can DNA methylation tell us about a cell when its RNA expression is missing? When both measurements are available, how much does it help to learn a joint representation?

| Task | What the model sees | What it produces | Experiment |
| --- | --- | --- | --- |
| [Cross-modal prediction](translation/README.md) | DNA methylation at test time | An RNA expression profile for each cell | [12 runs across six residual weights](translation/outputs/ablation_alpha.csv) |
| [Joint clustering](clustering/README.md) | RNA expression and DNA methylation | A cluster assignment for each cell | [Three representations compared](clustering/examples/synthetic/metrics.csv) |

The two studies use **separate synthetic datasets**, each with one random seed. Both ask how much a neural model adds to a simpler baseline. The original course data are excluded.

## 1. How much does a residual network improve prediction?

The baseline estimates a cell's RNA profile by weighting the average profiles of known cell types. A neural network then predicts a correction. On 80 synthetic test cells, the largest observed gain in overall Pearson correlation was **0.000059** (0.964388 to 0.964447). At the default residual weight of 0.4, the baseline alone scored slightly higher.

![Pearson correlation and RMSE across six residual weights for two training protocols](translation/outputs/ablation_alpha.png)

[Run the experiment](translation/README.md#3-reproduce-the-experiment) · [Model and evaluation](translation/METHOD.md) · [Input format](translation/DATA.md)

## 2. Do better-separated clusters match the known groups?

The 300 synthetic pairs came from **five groups**, yet all three methods found **four clusters**. The shared/private embedding had the highest silhouette score (0.5314). Simply concatenating principal components gave a slightly higher adjusted Rand index (0.7156 vs. 0.7127). The clearer separation in the learned space did not consistently improve agreement with the labels.

![Three independent UMAP projections colored by the clusters found in each representation](clustering/examples/synthetic/umap.png)

Colors and coordinates are local to each panel. This experiment tests representation learning and clustering only. It skips genomic preprocessing and gene selection.

[Run the comparison](clustering/README.md#reproduce-the-comparison) · [Method and DecAlign attribution](clustering/README.md#method-and-course-materials) · [Course slides in Chinese](clustering/METHOD.pdf)

## Getting started

Clone once, then follow the [prediction guide](translation/README.md) or the [clustering guide](clustering/README.md) from the repository root. Each guide starts by entering its own directory and uses a separate Python environment. The reported runs used Python 3.12.

```bash
git clone https://github.com/BiYihan2005/single-cell-multiomics.git
cd single-cell-multiomics
```

Both modules retain their MIT licenses and copyright notices. See [translation](translation/LICENSE) and [clustering](clustering/LICENSE).

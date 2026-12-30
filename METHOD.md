# Methodology

This document describes the modeling logic behind the single-cell cross-modal translation pipeline.

## 1. Problem Formulation

For $n$ cells, let the methylation and RNA matrices have the following shapes.

$$
X^{\mathrm{met}} \in \mathbb{R}^{n \times d_m}, \qquad Y^{\mathrm{rna}} \in \mathbb{R}^{n \times d_r}.
$$

For each cell $i$, we seek a mapping from methylation features to RNA expression.

$$
f: X^{\mathrm{met}}_i \mapsto Y^{\mathrm{rna}}_i.
$$

The challenge is that $d_r$ can be large, the two modalities are not directly aligned feature by feature, and single-cell measurements often contain strong technical noise.

## 2. Key Modeling Assumption

The model assumes that RNA expression has two components.

$$
Y_i \approx \text{cell-type-level expression} + \text{cell-level residual variation}.
$$

The first component is captured by RNA prototypes for major cell types. The second component is modeled by a residual neural network using methylation-derived representations.

## 3. Methylation Representation

Four transformations produce the representation used by both stages.

1. Impute missing values using feature means.
2. Filter zero-variance features.
3. Standardize each feature.
4. Reduce dimensionality with PCA.

$$
Z = \mathrm{PCA}(\mathrm{scale}(\mathrm{filter}(\mathrm{impute}(X^{\mathrm{met}})))).
$$

The choice of preprocessing mode determines which values contribute to the fit.

- `train_only` fits transforms on training methylation values and applies them to test cells. This is the default for the synthetic experiment. Both modes first align shared feature names.
- `transductive` fits unsupervised transforms on the combined train and test methylation matrix. This can be useful in competition-style transductive settings, but it should be reported explicitly.

## 4. Soft Cell-Type Inference

A logistic regression estimates the probability of each major type from methylation principal components.

$$
P_{ik} = \Pr(c_i = k \mid Z_i), \quad k = 1, \dots, K.
$$

The output has one row per test cell and one column per type.

$$
P_{\mathrm{test}} \in \mathbb{R}^{n_{\mathrm{test}} \times K}.
$$

Soft probabilities are preferred over hard labels because single-cell states can be continuous, transitional, or uncertain. A probability vector preserves this uncertainty and allows multiple cell-type prototypes to contribute to the predicted expression profile.

## 5. RNA Prototype Construction

For each major cell type $k$, define the set of training cells belonging to that type as $S_k$. Each prototype is the mean of its training profiles.

$$
C_k = \frac{1}{|S_k|} \sum_{i \in S_k} Y_i .
$$

Stack the prototypes into a matrix with one row per type.

$$
C \in \mathbb{R}^{K \times d_r}.
$$

For each cell, weight the profiles by the probability vector $P_i$.

$$
\widehat{Y}^{\mathrm{proto}}_i = P_i C .
$$

The training residuals depend on `--prototype_folds`.

- `1` uses all training cells for both the classifier and the RNA means. A cell contributes to its own prototype.
- A value of two or more builds stratified folds. For each held fold, fit a classifier and compute RNA means using the other folds. Predict the held cells with these estimates. Every type needs at least as many examples as folds.

In both cases the test probabilities and RNA means use the full training set. The five-fold option cross-fits only the supervised prototype step. It shares the unsupervised training representation across folds.

## 6. Residual Neural Correction

Subtract the prototype prediction to obtain the training target.

$$
R_i = Y_i - \widehat{Y}^{\mathrm{proto}}_i .
$$

The neural network predicts this residual from the methylation representation.

$$
g_{\theta}(Z_i) \approx R_i .
$$

The residual network is a multilayer perceptron with residual blocks. Each block adds a learned transformation to its input.

$$
h_{\ell+1} = \sigma\left( h_{\ell} + F_{\ell}(h_{\ell}) \right) .
$$

Here $F_{\ell}$ is a feed-forward transformation and $\sigma$ is ReLU.

## 7. Training Objective

The network minimizes mean squared error over the $m$ cells in a batch and all $d_r$ outputs.

$$
\mathcal{L}_{\mathrm{res}} = \frac{1}{m d_r} \sum_{i=1}^{m} \left\| g_{\theta}(Z_i) - R_i \right\|_2^2 .
$$

The residual network uses a random 10% split of training cells for early stopping by default. The checkpoint with the lowest validation loss is used for prediction. The split occurs after preprocessing and prototype estimation. Validation cells can therefore influence the training targets of other cells, even with out-of-fold prototypes. This loss serves only to choose a checkpoint. The test RNA matrix remains separate throughout fitting.

## 8. Final Prediction

The residual weight $\alpha$ sets the contribution of the network at prediction time.

$$
\widehat{Y}_{\mathrm{test}} = P_{\mathrm{test}}C + \alpha g_{\theta}(Z_{\mathrm{test}}) .
$$

The default post-processing step clips negative values to zero.

$$
\widehat{Y}_{\mathrm{test}} \leftarrow \max\left( \widehat{Y}_{\mathrm{test}}, 0 \right) .
$$

## 9. Residual-weight ablation

At $\alpha=0$ the prototype alone determines the prediction. The runner still trains the residual network to keep the procedure fixed. It multiplies the predicted correction by zero. At $\alpha=1$ the entire predicted correction is added before clipping.

[The experiment](scripts/run_ablation.py) repeats the same synthetic task at six weights for each training protocol. It resets the seed for every fit. The five-fold setting changes how the residual targets are made, while the test prototypes stay fixed. The matching baseline scores provide a check on this separation.

See [all scores](outputs/ablation_alpha.csv) and the [metric definitions](DATA.md#evaluation-files). At a weight of 0.2 the in-sample run shows a small improvement in overall Pearson correlation, while mean per-gene Pearson falls slightly. These summaries answer different questions because pooling all entries also includes differences in average expression between genes.

## 10. Limits of the comparison

- One synthetic seed does not measure variability or real-data generalization.
- Comparing weights on the same test set is exploratory. Choose a weight on a separate validation set before any confirmatory test.
- A fully independent validation estimate would require splitting cells before fitting any transformation or prototype.
- The current pipeline densifies matrices, which limits scalability.

# Method: Biology-Aware Decoupled Alignment for Multi-Omics Clustering

**Method credit.** Chengxuan Qian, Shuo Xing, Shawn Li, Yue Zhao and Zhengzhong Tu. [DecAlign: Hierarchical Cross-Modal Alignment for Decoupled Multimodal Representation Learning](https://arxiv.org/abs/2503.11892). ICLR 2026, arXiv:2503.11892. [Conference paper](https://openreview.net/forum?id=LasUPe2UxG).

The split into shared and private branches and distribution matching follow ideas in that paper. Here two autoencoders operate on PCA coordinates. Paired MSE and MMD align shared features. The private branches use paired contrastive loss and prototypes from graph pseudo-labels. The original optimal transport and fusion transformer are absent. The downstream task here is unsupervised clustering.

## 1. Problem setting

The input contains two single-cell modalities:

- **RNA modality**: cell-by-gene expression matrix.
- **MET modality**: cell-by-genomic-bin methylation matrix.

The central difficulty is feature-space mismatch. RNA columns are genes, while MET columns are 10kb genomic bins. A concatenated PCA baseline tests how much a learned fusion stage adds once the input coordinates are fixed.

The pipeline solves this by first converting methylation bins into gene-level promoter and gene-body features, so that both modalities can be compared through a shared gene index.

## 2. RNA preprocessing

RNA counts are normalized by cell-level library size and then log-transformed:

$$
X_{RNA}^{norm} = \log(1 + 10^4 \cdot X_{RNA} / s_i),
$$

where $s_i$ is the total count of cell $i$. Ensembl IDs are parsed to base gene IDs, and duplicated gene IDs are merged by averaging their expression values.

This produces a stable cell-by-gene matrix for downstream matching with GENCODE annotation.

## 3. Methylation bin-to-gene aggregation

For each gene, the transcription start site is determined by strand:

$$
TSS_g =
\begin{cases}
start_g, & strand_g = + \\
end_g, & strand_g = -
\end{cases}
$$

The promoter region is defined as a window around the TSS. By default, the promoter window is $\pm 2kb$. Gene body is defined from gene start to gene end, with the intersection of the bin, body and promoter removed from each body weight by default. Subtracting the entire bin–promoter overlap would incorrectly subtract bases outside the gene. Regenerate cached features made before this correction.

For a methylation bin $b$ and gene $g$, the overlap weight is

$$
w_{b,g} = \max(0, \min(end_b, end_g) - \max(start_b, start_g)).
$$

Promoter and body methylation are computed by overlap-weighted averaging:

$$
M_g^{promoter} = \frac{\sum_b m_b w_{b,g}^{promoter}}{\sum_b w_{b,g}^{promoter}},
\quad
M_g^{body} = \frac{\sum_b m_b w_{b,g}^{body}}{\sum_b w_{b,g}^{body}}.
$$

Promoter methylation is further transformed into promoter activity:

$$
A_g^{promoter} = 1 - M_g^{promoter}.
$$

This step turns sparse genomic-position features into interpretable regulatory features aligned with RNA genes.

## 4. Gene selection with cross-modal evidence

The pipeline avoids selecting genes only by high expression variance. It combines three types of evidence:

### 4.1 Highly variable genes

RNA variance captures genes that separate cell states in the expression space.

### 4.2 RNA-MET correlation

For each gene, the pipeline computes Pearson correlation between RNA expression and promoter activity/body methylation. The score keeps the strongest absolute relationship:

$$
S_g^{corr} = \max(|corr(RNA_g, A_g^{promoter})|, |corr(RNA_g, M_g^{body})|).
$$

### 4.3 LightGBM cross-modal predictability

LightGBM is used as a nonlinear feature selector on paired cells. Two prediction directions are used:

1. RNA gene features $\rightarrow$ MET principal components.
2. MET promoter/body features $\rightarrow$ RNA principal components.

The prediction target is the other modality's low-dimensional PCA representation rather than thousands of raw genes. This reduces noise and focuses feature importance on the major cross-modal structure.

The final gene score is a weighted rank aggregation:

$$
S_g = \alpha S_g^{HVG} + \beta S_g^{corr} + \gamma S_g^{RNA\rightarrow MET} + \delta S_g^{MET\rightarrow RNA}.
$$

The default selection targets 1,500 genes, subject to eligible candidates.

## 5. PCA compression

Selected RNA and MET features are standardized and projected to 22 principal components. PCA is used here as a denoising layer before neural alignment, not as the final embedding.

## 6. Shared/private representation learning

Each modality has its own encoder. The encoder outputs two latent components:

- **shared latent representation**: expected to capture cross-modal biological structure;
- **private latent representation**: expected to retain modality-specific variation.

A decoder reconstructs the PCA input from the concatenated shared and private representations.

The total loss is

$$
\mathcal{L} =
\lambda_{rec}\mathcal{L}_{rec} +
\lambda_{dec}\mathcal{L}_{decouple} +
\lambda_{common}\mathcal{L}_{common} +
\lambda_{private}\mathcal{L}_{private}.
$$

### Reconstruction loss

The paired reconstruction term is

$$
\mathcal{L}_{rec} = \|\hat{x}_{RNA} - x_{RNA}\|_2^2 + \|\hat{x}_{MET} - x_{MET}\|_2^2.
$$

Training also adds half the sum of the two reconstruction MSEs from independently sampled modality batches.

### Decoupling loss

Penalizes overlap between shared and private latent factors, encouraging them to learn different information.

### Common alignment loss

Aligns shared latent spaces with paired-cell MSE and distribution-level MMD:

$$
\mathcal{L}_{common} =
\eta \|z_{RNA}^{shared} - z_{MET}^{shared}\|_2^2 +
(1-\eta) MMD(z_{RNA}^{shared}, z_{MET}^{shared}).
$$

### Private alignment loss

Uses paired-cell contrastive learning and pseudo-label prototype alignment. Pseudo-labels are generated from a joint RNA-MET PCA graph during training and are used only as structural hints, not as final cluster labels.

## 7. Unified embedding and Leiden clustering

After training, each cell receives a normalized embedding. For paired cells, RNA and MET embeddings are averaged:

$$
z_i = normalize(0.5z_i^{RNA} + 0.5z_i^{MET}).
$$

For single-modality cells, the available modality embedding is used directly. This is possible because the encoders have been aligned into a shared semantic space.

The final clustering is performed by building a cosine KNN graph on the unified embedding and applying Leiden community detection. The original course configuration uses these defaults. The cluster count is checked after inference and can vary with data and software versions.

```text
n_neighbors = 18
metric = cosine
resolution = 0.50
expected_clusters = 10
```

## 8. Engineering choices

The main script records the following choices and diagnostics.

- fixed seed to reduce run-to-run variation;
- chunked methylation processing for memory control;
- median imputation and variance filtering for methylation bins;
- saved diagnostics for methylation aggregation, feature selection, LightGBM folds, training history, and final clustering;
- cached preprocessing and LightGBM diagnostics for faster local iteration.

## 9. Comparing clusterings

The evaluation script intersects RNA and MET IDs, requires learned embeddings for every pair and recomputes all three graphs on the same sorted IDs. Thus a comparison on incomplete inputs can differ from the full-union submission. The RNA-only graph uses only RNA coordinates at clustering time, but upstream gene selection in the original pipeline uses both views. The synthetic comparison bypasses that selection.

ARI, NMI, homogeneity and completeness use only the optional reference labels. Cosine silhouette is computed on the original clustering coordinates. Calinski–Harabasz and Davies–Bouldin use Euclidean geometry and can differ across representations even for similar cluster assignments. Internal scores are undefined for one cluster or all singletons. UMAP is for display only.

The pseudo-label graph and unsupervised reconstruction batches can include validation rows. Validation reconstruction is a training diagnostic. The synthetic fixture measures agreement with known mixture labels on the fitted rows. Neither quantity measures prediction on new cells.

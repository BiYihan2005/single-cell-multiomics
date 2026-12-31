# Shared/private embeddings for single-cell clustering

**English** · [简体中文](README.zh-CN.md)　|　[Project overview](../README.md)

Can a learned representation recover groups more accurately than concatenating two sets of principal components? This project compares RNA coordinates, concatenated RNA and methylation (MET) coordinates, and a shared/private autoencoder under the same cosine neighbor graph settings and Leiden resolution.

## A comparison with known labels

![Separate UMAP projections of 300 synthetic pairs, colored by the four clusters each method found](examples/synthetic/umap.png)

| Synthetic input | Clusters | ARI | NMI | Cosine silhouette |
| --- | ---: | ---: | ---: | ---: |
| First view only (RNA PCs) | 4 | 0.7032 | 0.7963 | 0.3805 |
| Concatenated PCs | 4 | **0.7156** | 0.8021 | 0.3924 |
| Shared/private embedding | 4 | 0.7127 | **0.8043** | 0.5314 |

The generator sampled **five** latent groups. All three methods recovered four clusters. Concatenation scored slightly higher on adjusted Rand index (ARI). The learned embedding had the highest normalized mutual information (NMI) and silhouette. A clearer separation in the learned space did not translate into a consistent lead on the known labels. Colors and plot coordinates are local to each panel.

[All seven metrics](examples/synthetic/metrics.csv) · [Cluster assignments](examples/synthetic/paired_clusters.csv) · [Generator](src/synthetic_demo.py)

The demo creates two noisy random projections of 300 paired samples, fits 22 PCs per view and trains for 20 epochs on CPU. It uses seed 42, 18 neighbors and resolution 0.50. Labels are withheld from training and used to score the fitted samples. This single run tests representation learning and clustering only. It skips genomic preprocessing and gene selection. The original course dataset is unavailable here.

## Reproduce the comparison

Start at the repository root. The first command enters `clustering/`. Run the remaining commands on this page from that directory.

```bash
cd clustering
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/synthetic_demo.py
python -m unittest discover -s tests
```

The checked-in run used Python 3.12, NumPy 2.3.5, scikit-learn 1.10.0, PyTorch 2.16.0, Scanpy 1.12.6, leidenalg 0.12.0 and umap-learn 0.6.1. Library and hardware changes can affect results.

## Mapping bins to genes

For each gene, the transcription start site (TSS) is the start on the positive strand and the end on the negative strand. The default promoter window extends 2,000 bases on each side of the TSS, clipped at zero. A bin contributes to a region in proportion to the length of their overlap.

```text
Example on the positive strand, illustrative coordinates

                 TSS
       80        100       120                 160       200
bin    [========================================)
gene             [========================================)
prom.  [===================)                        40 bases in bin
body                       [====================)   40 bases in bin
```

Here the bin covers 60 bases of the gene. Only 20 of those bases are inside the promoter. With the default `body_exclude_promoter`, the body weight is 60 − 20 = 40. An earlier implementation subtracted the entire 40-base promoter overlap. Rebuild old cached features before comparing runs. The pipeline takes a separate weighted mean for each region, then combines RNA variance, paired correlations and cross-fitted LightGBM importances for gene selection.

## Running the course pipeline

See [input files](data/README.md) and [method details](METHOD.md). The original course configuration targets 1,500 genes and uses 22 PCs, 18 neighbors and resolution 0.50. The repository has no search log establishing how these values were selected. The original run checks for ten clusters **after** Leiden. Use `--expected-clusters 0` for other datasets. The example below disables the check.

```bash
python src/shared_private_pipeline.py \
  --rna data/adata_rna.h5ad --met data/adata_met.h5ad \
  --gencode-bed data/gencode.hg38.v29.genes.bed \
  --output-dir outputs/run --expected-clusters 0
python src/evaluate_clustering.py outputs/run --output outputs/comparison
```

The pipeline writes `submission.csv` for the union of IDs and records diagnostics, model history, PCA matrices and `unified_embeddings.csv`. The [evaluator](src/evaluate_clustering.py) rebuilds all three graphs on **paired IDs only**. The RNA graph uses RNA coordinates after joint feature selection. For external scores, append `--labels labels.csv` with unique `id,label` rows covering every pair. Without labels it reports cosine silhouette, Calinski–Harabasz and Davies–Bouldin. These scores describe the geometry of each input space.

## Method and course materials

This project adapts the shared/private split and MMD alignment from Chengxuan Qian, Shuo Xing, Shawn Li, Yue Zhao and Zhengzhong Tu, [DecAlign: Hierarchical Cross-Modal Alignment for Decoupled Multimodal Representation Learning](https://arxiv.org/abs/2503.11892), ICLR 2026, arXiv:2503.11892. It uses graph pseudo-labels, contrastive loss and reconstruction in place of the paper’s full transport and transformer architecture. [Implementation notes](METHOD.md)

The [24-page course presentation in Chinese](METHOD.pdf) documents the original experiment, code excerpts and paper framework. Page 17 cites the source paper. See [METHOD.md](METHOD.md) for the current implementation and corrected interval weights. The course results in the slides are separate from the synthetic comparison above.

[MIT License](LICENSE)

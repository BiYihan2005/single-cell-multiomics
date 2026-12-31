# Data directory

Place the local data files here before running the pipeline:

```text
data/
  adata_rna.h5ad
  adata_met.h5ad
  gencode.hg38.v29.genes.bed
```

Raw single-cell data files are intentionally excluded from this repository because they may be large and may have separate redistribution restrictions. The pipeline only requires local file paths and does not assume that the data are tracked by Git.

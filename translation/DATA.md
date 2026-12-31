# Data Format

This repository does not include the original course or benchmark dataset. Raw single-cell data may have redistribution restrictions, and large `.h5ad` files are not suitable for a lightweight public GitHub repository.

## Required Files

The pipeline expects three local AnnData files.

```text
data/raw/adata_rna_train.h5ad
data/raw/adata_met_train.h5ad
data/raw/adata_met_test.h5ad
```

## 1. RNA Training Data

`adata_rna_train.h5ad`

- Each row represents a training cell.
- Each column represents a gene.
- `obs_names` holds cell IDs.
- `var_names` holds gene IDs or names.
- `X` contains the RNA expression matrix.

## 2. Methylation Training Data

`adata_met_train.h5ad`

- Each row represents a training cell.
- Each column represents a methylation feature.
- `obs_names` holds cell IDs.
- `var_names` holds methylation feature IDs.
- `obs["MajorType"]` contains the labels used for prototype construction.

Use this argument to select a different label column.

```bash
--major_type_col YOUR_COLUMN_NAME
```

## 3. Methylation Test Data

`adata_met_test.h5ad`

- Each row represents a test cell.
- Each column represents a methylation feature.
- `obs_names` holds cell IDs.
- RNA labels are not required.

## Alignment Rules

Training uses the intersection of RNA and methylation cell IDs.

$$
\mathcal{I}_{\mathrm{train}} = \mathrm{obs}\!\left(X^{\mathrm{met}}_{\mathrm{train}}\right) \cap \mathrm{obs}\!\left(Y^{\mathrm{rna}}_{\mathrm{train}}\right).
$$

Methylation features are also aligned between training and test methylation matrices by shared `var_names`.

## Synthetic Demo Data

Run this command from the `translation/` directory to generate synthetic inputs and a separate evaluation target.

```bash
python scripts/make_synthetic_h5ad.py --output_dir data/synthetic
```

The defaults generate 300 training cells, 80 test cells, 600 methylation features, 120 RNA outputs and five synthetic types with seed 42. Training and test RNA share the same type centers and cross-modal weight matrix, with separate noise draws. Test RNA is saved to `ground_truth.csv`. Test methylation has no type labels. The synthetic values only exercise the pipeline and evaluation protocol.

## Evaluation files

Both prediction and truth CSVs use the first column for cell IDs and one numeric column per gene. Identifiers must be unique and nonempty on each axis. The [evaluator](src/evaluate.py) preserves strings such as `001`, rejects non-finite values and requires at least two cells and two genes. It reorders predictions to match the truth and rejects unequal ID sets.

[The ablation CSV](outputs/ablation_alpha.csv) has one row per combination of `alpha` and `prototype_folds`. The standalone evaluator writes the same metrics without those two experiment settings.

| Columns | Interpretation |
|---|---|
| `pearson`, `spearman` | Correlation across all aligned entries after flattening. Spearman uses average ranks for ties. |
| `rmse`, `mae` | Root mean squared error and mean absolute error across all entries |
| `gene_pearson_*`, `gene_spearman_*` | One correlation per gene across test cells |
| `cell_pearson_*`, `cell_spearman_*` | One correlation per test cell across genes |

Each correlation distribution includes the mean and `p10`, `p25`, `p50` (median), `p75` and `p90` percentiles. Constant vectors make a correlation undefined. The evaluator excludes them from these summaries and reports both `valid` and `total` counts. Undefined statistics are blank in the CSV.

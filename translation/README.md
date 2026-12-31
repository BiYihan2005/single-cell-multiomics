# Single-cell cross-modal translation

**English** · [简体中文](README.zh-CN.md)　|　[Project overview](../README.md)

Does a residual network improve on a cell-type prototype when predicting RNA expression from methylation? On this **synthetic test set**, the best observed improvement in overall Pearson correlation was only 0.000059. The demo's default residual weight of 0.4 performed slightly worse than the prototype alone.

![Synthetic test scores for in-sample and five-fold training prototypes. Both peak near a weight of 0.2, then lose ground against the baseline.](outputs/ablation_alpha.png)

[All 12 runs and metric distributions](outputs/ablation_alpha.csv) · [Reproduce the experiment](#3-reproduce-the-experiment) · [Method](METHOD.md) · [Data format](DATA.md)

## 1. How much does the residual help?

The first stage estimates cell-type probabilities from methylation and uses them to mix the mean RNA profiles of the training types. The second stage predicts the residual from the same methylation representation. At $\alpha=0$ only the prototype contributes to the final prediction.

$$
\widehat{Y}_{\mathrm{test}} = \max\left(0, P_{\mathrm{test}} C + \alpha g_{\theta}(Z_{\mathrm{test}})\right).
$$

The [ablation script](scripts/run_ablation.py) compares two ways of building the training residuals. **In-sample** uses the same cells to fit and predict the training prototypes. **Five-fold out-of-fold (OOF)** excludes each held fold from both classifier fitting and the RNA means. Both use all training cells to predict test prototypes, so their scores agree at $\alpha=0$.

| Residual weight | In-sample Pearson ↑ | In-sample RMSE ↓ | OOF Pearson ↑ | OOF RMSE ↓ |
|---:|---:|---:|---:|---:|
| 0.0 | 0.964388 | 0.395389 | 0.964388 | 0.395389 |
| 0.2 | 0.964447 | 0.395066 | 0.964446 | 0.395074 |
| 0.4 | 0.964344 | 0.395632 | 0.964338 | 0.395667 |
| 0.6 | 0.964079 | 0.397083 | 0.964064 | 0.397163 |
| 0.8 | 0.963653 | 0.399409 | 0.963626 | 0.399552 |
| 1.0 | 0.963066 | 0.402594 | 0.963025 | 0.402815 |

At 0.2, RMSE fell by 0.000323 in-sample and 0.000315 with OOF. At 0.4 and above, both protocols lost ground on both metrics. The [generator](scripts/make_synthetic_h5ad.py) gives each type a shared center in each modality. That structure may explain why prototypes already do well.

These comparisons use one seed and one test matrix. The small differences provide limited evidence for adding a residual network. Selecting 0.2 on this test set would require a fresh evaluation to estimate its performance. No biological or external benchmark result is claimed.

## 2. Which data can the model see?

| `--preprocess_mode` | Where the transforms are fitted |
|---|---|
| `train_only` (default, all 12 runs) | Training methylation values only. Apply the fitted imputation, variance filter, standardization and PCA to test cells. |
| `transductive` | Combined training and test methylation values. Use this setting only where test inputs may inform the transforms, and report it explicitly. |

Both modes align shared feature IDs. The prediction pipeline never reads the synthetic test RNA file. The evaluator reads it only after predictions are saved.

`--prototype_folds` controls the supervised prototype stage separately. The OOF option still shares preprocessing across training folds. The neural network's early-stopping split is drawn **after** training prototypes are built, so its loss is only an internal checkpoint criterion. See [the method and limitations](METHOD.md).

## 3. Reproduce the experiment

Start at the repository root. The first command enters `translation/`. Run the remaining commands on this page from that directory.

The full comparison uses CPU, seed 42, 300 training cells, 80 test cells, five synthetic types, 600 methylation features and 120 RNA outputs. Each fit uses 64 principal components, hidden width 128, two residual blocks, batches of 32 and up to 20 epochs.

```bash
cd translation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
bash scripts/run_ablation.sh
```

The script generates inputs and checkpoints in a temporary directory. It rewrites [the CSV](outputs/ablation_alpha.csv) and [the two-panel plot](outputs/ablation_alpha.png). The checked-in run used Python 3.12, NumPy 2.3.5, SciPy 1.18.1, scikit-learn 1.10.0 and PyTorch 2.16.0. Other versions and hardware can change the final digits.

### Score one prediction file

```bash
bash scripts/run_demo.sh
python src/evaluate.py outputs/demo_submission.csv data/synthetic/ground_truth.csv \
  --output outputs/demo_metrics.csv
```

The demo uses the available device automatically, in-sample prototypes and $\alpha=0.4$. The [evaluator](src/evaluate.py) aligns the two matrices by cell and gene ID. It prints and saves overall Pearson, Spearman, RMSE and MAE, plus distributions of correlations across genes and across cells. See [the CSV schema](DATA.md#evaluation-files).

### Use other local inputs

The repository contains no original course data. The [pipeline](src/cross_modal_translation_pipeline.py) accepts three local AnnData files in the [documented format](DATA.md).

```bash
python src/cross_modal_translation_pipeline.py \
  --rna_train data/raw/adata_rna_train.h5ad \
  --met_train data/raw/adata_met_train.h5ad \
  --met_test data/raw/adata_met_test.h5ad \
  --output outputs/submission.csv \
  --model_path models/residual_expression_net.pt \
  --preprocess_mode train_only --prototype_folds 1 --residual_weight 0.4
```

[MIT License](LICENSE)

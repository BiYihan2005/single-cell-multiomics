"""Vary only the residual weight within each prototype training protocol."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import pandas as pd

from make_synthetic_h5ad import make_synthetic_data

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cross_modal_translation_pipeline import parse_args, run_pipeline
from evaluate import evaluate


def run(folder):
    make_synthetic_data(folder, seed=42)
    rows = []
    for folds in (1, 5):
        for alpha in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
            pred = folder / "pred.csv"
            args = parse_args([
                "--rna_train", str(folder / "adata_rna_train.h5ad"),
                "--met_train", str(folder / "adata_met_train.h5ad"),
                "--met_test", str(folder / "adata_met_test.h5ad"),
                "--model_path", str(folder / "network.pt"), "--output", str(pred),
                "--pca_components", "64", "--hidden_dim", "128", "--n_blocks", "2",
                "--epochs", "20", "--batch_size", "32", "--device", "cpu",
                "--prototype_folds", str(folds), "--residual_weight", str(alpha),
            ])
            run_pipeline(args)
            rows.append(dict(alpha=alpha, prototype_folds=folds,
                             **evaluate(pred, folder / "ground_truth.csv")))
    return pd.DataFrame(rows)


def plot(frame, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, metric, title in zip(axes, ("pearson", "rmse"), ("Pearson  ↑", "RMSE  ↓")):
        for folds, label, color, marker in [(1, "In-sample", "#245991", "o"),
                                             (5, "5-fold OOF", "#ad4d22", "s")]:
            sub = frame[frame.prototype_folds == folds]
            ax.plot(sub.alpha, sub[metric], marker=marker, color=color, label=label)
        ax.set(title=title, xlabel="Residual weight α", xticks=sub.alpha)
        ax.axvline(0, color="#526370", ls=":", zorder=-1)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("Synthetic test set   /   α = 0 is the prototype-only baseline", weight="bold")
    fig.savefig(path, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        scores = run(Path(temp))
    output = Path("outputs")
    output.mkdir(exist_ok=True)
    scores.to_csv(output / "ablation_alpha.csv", index=False, float_format="%.9g")
    plot(scores, output / "ablation_alpha.png")
    print(scores.iloc[:, :6].to_string(index=False))

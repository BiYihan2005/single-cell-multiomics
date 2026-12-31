"""Test the embedding and clustering stages on two random views of one latent mixture."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

import shared_private_pipeline as pipeline
from evaluate_clustering import compare


def make_views(path):
    rng = np.random.default_rng(42)
    group = np.repeat(np.arange(5), 60)
    rng.shuffle(group)
    ids = pd.Index([f"sample_{i:03d}" for i in range(len(group))], name="id")
    latent = rng.normal(size=(5, 6))[group] + rng.normal(0, .65, (len(group), 6))
    views = []
    for name in ("rna", "met"):
        x = latent @ rng.normal(size=(6, 48)) + rng.normal(0, 2, (len(group), 48))
        pcs = PCA(22, svd_solver="full").fit_transform(x).astype("float32")
        pipeline.save_matrix_csv(path / f"{name}_pca.csv", ids, pcs, "PC")
        views.append(pcs)
    return ids, views, group


def demo(path):
    torch.set_num_threads(1)
    pipeline.set_seed(42)
    ids, (rna, met), truth = make_views(path)
    # Only the training defaults are needed here. No course data or input files are read.
    args = pipeline.parse_args(["--rna", "unused", "--met", "unused", "--gencode-bed", "unused",
                                "--output-dir", str(path), "--epochs", "20", "--min-epochs", "20",
                                "--device", "cpu", "--expected-clusters", "0"])
    pseudo = pipeline.make_joint_pseudo_labels(ids, rna, ids, met, path,
                                               args.pseudo_neighbors, args.pseudo_resolution)
    r_model, m_model, _ = pipeline.train_models(ids, rna, ids, met, pseudo, args)
    r = pipeline.encode_model_parts(r_model, rna, args.batch_size)[2]
    m = pipeline.encode_model_parts(m_model, met, args.batch_size)[2]
    pipeline.build_unified_embeddings(ids, r, ids, m, path)
    pd.Series(truth, index=ids, name="label").to_csv(path / "truth.csv")
    compare(path, Path("examples/synthetic"), path / "truth.csv")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        demo(Path(tmp))

"""Compare three feature spaces on the same paired observations using Leiden."""
import argparse
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn import metrics


def read_table(path):
    frame = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    table = frame.set_index("id")
    if table.empty or not table.index.is_unique or "" in table.index:
        raise ValueError(f"Expected unique, nonempty IDs and data in {path}")
    return table


def quality(x, clusters, truth=None):
    result = {"n": len(x), "k": len(np.unique(clusters))}
    if 1 < result["k"] < len(x):
        result.update(
            silhouette_cosine=metrics.silhouette_score(x, clusters, metric="cosine"),
            calinski_harabasz=metrics.calinski_harabasz_score(x, clusters),
            davies_bouldin=metrics.davies_bouldin_score(x, clusters),
        )
    else:
        result.update(silhouette_cosine=np.nan, calinski_harabasz=np.nan, davies_bouldin=np.nan)
    if truth is not None:
        result.update(
            ari=metrics.adjusted_rand_score(truth, clusters),
            nmi=metrics.normalized_mutual_info_score(truth, clusters),
            homogeneity=metrics.homogeneity_score(truth, clusters),
            completeness=metrics.completeness_score(truth, clusters),
        )
    return result


def inputs(folder, labels):
    rna, met, learned = [read_table(folder / f"{f}.csv").astype(float)
                         for f in ("rna_pca", "met_pca", "unified_embeddings")]
    paired = rna.index.intersection(met.index).sort_values()
    if len(paired) < 3 or not paired.isin(learned.index).all():
        raise ValueError("Need at least three paired IDs and an embedding for every pair")
    truth = None
    if labels is not None:
        reference = read_table(labels)["label"]
        if not paired.isin(reference.index).all() or reference.loc[paired].eq("").any():
            raise ValueError("Supply one label per paired ID")
        truth = reference.loc[paired].to_numpy()
    r, m = rna.loc[paired].to_numpy(), met.loc[paired].to_numpy()
    spaces = {"RNA PCs": r, "Concatenated PCs": np.column_stack((r, m)),
              "Shared/private": learned.loc[paired].to_numpy()}
    for name, x in spaces.items():
        if not np.isfinite(x).all() or (np.linalg.norm(x, axis=1) == 0).any():
            raise ValueError(f"{name} has a nonfinite or zero vector")
    return paired, spaces, truth


def compare(folder, output, labels=None, neighbors=18, resolution=0.5, seed=42):
    paired, spaces, truth = inputs(folder, labels)
    if not 2 <= neighbors < len(paired):
        raise ValueError("Choose 2 <= neighbors < number of paired rows")
    output.mkdir(parents=True, exist_ok=True)
    scores, assignments = [], pd.DataFrame(index=paired)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, (name, x) in zip(axes, spaces.items()):
        data = ad.AnnData(X=x.astype(np.float32))
        data.obs_names = paired
        sc.pp.neighbors(data, n_neighbors=neighbors, metric="cosine", use_rep="X", random_state=seed)
        sc.tl.leiden(data, resolution=resolution, random_state=seed, key_added="cluster", flavor="leidenalg")
        clusters = data.obs["cluster"].to_numpy().astype(int)
        assignments[name] = clusters
        stats = quality(data.X, clusters, truth)
        scores.append(dict(method=name, seed=seed, neighbors=neighbors, resolution=resolution, **stats))
        sc.tl.umap(data, random_state=seed)
        ax.scatter(*data.obsm["X_umap"].T, c=clusters, cmap="tab10" if stats["k"] <= 10 else "gist_rainbow",
                   vmin=0, vmax=max(9, stats["k"] - 1), s=12, linewidths=0, alpha=.85)
        ax.set_title(f"{name}  ·  k = {stats['k']}")
        ax.set_axis_off()
    fig.suptitle(f"Leiden on {len(paired)} paired observations   /   separate UMAPs, local cluster colors")
    fig.savefig(output / "umap.png", dpi=160)
    plt.close(fig)
    assignments.to_csv(output / "paired_clusters.csv", index_label="id")
    frame = pd.DataFrame(scores)
    frame.to_csv(output / "metrics.csv", index=False, float_format="%.8g")
    print(frame.to_string(index=False))
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Pipeline output directory")
    parser.add_argument("--output", type=Path, default=Path("outputs/comparison"))
    parser.add_argument("--labels", type=Path, help="Optional CSV with id,label columns")
    parser.add_argument("--neighbors", type=int, default=18)
    parser.add_argument("--resolution", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    compare(**vars(parser.parse_args()))

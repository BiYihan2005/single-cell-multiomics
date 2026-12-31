#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared/private representation learning for single-cell multi-omics clustering.

This script keeps the complete end-to-end path from raw RNA/MET h5ad
files and a GENCODE BED annotation file to the final clustering output.

Pipeline:
1. normalize scRNA-seq counts and aggregate methylation bins into
   gene-level promoter/body features;
2. select informative genes using HVG, RNA-MET correlation, and
   LightGBM cross-modal predictability;
3. build 22-dimensional PCA representations for RNA and MET;
4. train a shared/private representation model;
5. fuse paired/single-modality embeddings and run Leiden clustering.

Example:
python src/shared_private_pipeline.py \
  --rna data/adata_rna.h5ad \
  --met data/adata_met.h5ad \
  --gencode-bed data/gencode.hg38.v29.genes.bed \
  --output-dir outputs/pc22_n18_r0p5_k10
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_shared_private")

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler, normalize
from torch.utils.data import DataLoader, TensorDataset


SEED = 42
GENE_RE = re.compile(r"(ENSG\d+)")
EXPERIMENT_NAME = "shared-private-clustering"


# -----------------------------
# 0. Utilities
# -----------------------------

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if getattr(torch.backends, "cudnn", None) is not None:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def base_gene_id(name: str) -> Optional[str]:
    m = GENE_RE.search(str(name))
    return m.group(1) if m else None


def parse_bin_name(name: str) -> Tuple[str, int, int]:
    chrom, start, end = str(name).split("_")
    return chrom, int(start), int(end)


def save_matrix_csv(path: Path, ids: pd.Index, values: np.ndarray, prefix: str) -> None:
    cols = [f"{prefix}{i+1}" for i in range(values.shape[1])]
    pd.DataFrame(values, index=ids.astype(str), columns=cols).rename_axis("id").to_csv(path)


def fmt_float(x: float) -> str:
    return f"{x:.4f}".rstrip("0").rstrip(".").replace(".", "p")


# -----------------------------
# 1. RNA loading and gene matrix construction
# -----------------------------

def as_dense_float32(x) -> np.ndarray:
    if sparse.issparse(x):
        return x.toarray().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def load_normalized_rna_gene_matrix(rna_path: Path) -> Tuple[pd.Index, List[str], Dict[str, np.ndarray], np.ndarray]:
    print("[RNA] loading and normalize/log1p...")
    adata = sc.read_h5ad(rna_path)
    adata.var_names_make_unique()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    X = as_dense_float32(adata.X)
    gene_ids = [base_gene_id(v) for v in adata.var_names.astype(str)]

    gene_to_cols: Dict[str, List[int]] = {}
    for i, gid in enumerate(gene_ids):
        if gid is not None:
            gene_to_cols.setdefault(gid, []).append(i)
    compact = {gid: np.asarray(cols, dtype=np.int64) for gid, cols in gene_to_cols.items()}
    print(f"[RNA] cells={adata.n_obs}, base genes={len(compact):,}")
    return adata.obs_names.copy(), sorted(compact), compact, X


def build_rna_gene_matrix(X_rna: np.ndarray, gene_to_cols: Dict[str, np.ndarray], genes: Sequence[str]) -> np.ndarray:
    out = np.empty((X_rna.shape[0], len(genes)), dtype=np.float32)
    for j, gid in enumerate(genes):
        cols = gene_to_cols[gid]
        if len(cols) == 1:
            out[:, j] = X_rna[:, cols[0]]
        else:
            out[:, j] = X_rna[:, cols].mean(axis=1)
    return out


# -----------------------------
# 2. GENCODE intervals and MET aggregation
# -----------------------------

def load_gene_annotation(bed_path: Path, rna_gene_ids: set[str], promoter_window: int) -> pd.DataFrame:
    cols = ["chrom", "start", "end", "strand", "gene_id", "gene_name", "gene_type"]
    genes = pd.read_csv(bed_path, sep="\t", header=None, names=cols)
    genes = genes[genes["gene_id"].isin(rna_gene_ids)].copy()
    genes = genes.drop_duplicates("gene_id")
    genes["start"] = genes["start"].astype(np.int64)
    genes["end"] = genes["end"].astype(np.int64)
    tss = np.where(genes["strand"].to_numpy() == "+", genes["start"].to_numpy(), genes["end"].to_numpy())
    genes["tss"] = tss.astype(np.int64)
    genes["prom_start"] = np.maximum(0, tss - promoter_window).astype(np.int64)
    genes["prom_end"] = (tss + promoter_window).astype(np.int64)
    genes = genes.sort_values(["chrom", "start", "end"]).reset_index(drop=True)
    print(f"[GENCODE] matched genes={len(genes):,}; promoter_window={promoter_window}")
    return genes


def interval_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    left = max(a_start, b_start)
    right = min(a_end, b_end)
    return max(0, right - left)


def compute_bin_gene_weight_map(
    met_var_names: pd.Index,
    genes: pd.DataFrame,
    body_exclude_promoter: bool = True,
) -> Tuple[List[List[Tuple[int, float, float]]], List[str], pd.DataFrame]:
    """
    每个 methylation bin 映射到若干 gene：
      (gene_idx, promoter_overlap_len, body_overlap_len)
    body_overlap_len 可选择扣掉 promoter overlap，减少 promoter/body 泄漏。
    """
    gene_ids = genes["gene_id"].astype(str).tolist()
    by_chrom = {chrom: frame.copy() for chrom, frame in genes.groupby("chrom", sort=False)}
    bin_map: List[List[Tuple[int, float, float]]] = [[] for _ in range(len(met_var_names))]
    gene_index = {gid: i for i, gid in enumerate(gene_ids)}

    for bin_idx, name in enumerate(met_var_names.astype(str)):
        chrom, b_start, b_end = parse_bin_name(name)
        frame = by_chrom.get(chrom)
        if frame is None:
            continue

        # 粗筛：只要 gene body 或 promoter 可能 overlap
        candidates = frame[
            ((frame["start"] < b_end) & (frame["end"] > b_start))
            | ((frame["prom_start"] < b_end) & (frame["prom_end"] > b_start))
        ]
        if candidates.empty:
            continue

        links: List[Tuple[int, float, float]] = []
        for _, row in candidates.iterrows():
            gid = str(row["gene_id"])
            j = gene_index[gid]
            prom_ov = interval_overlap(b_start, b_end, int(row["prom_start"]), int(row["prom_end"]))
            body_ov_raw = interval_overlap(b_start, b_end, int(row["start"]), int(row["end"]))
            # 仅扣除 bin、gene body、promoter 三者共同覆盖的碱基。
            shared_ov = interval_overlap(
                b_start, b_end, max(int(row["start"]), int(row["prom_start"])),
                min(int(row["end"]), int(row["prom_end"])),
            )
            body_ov = body_ov_raw - shared_ov if body_exclude_promoter else body_ov_raw
            if prom_ov > 0 or body_ov > 0:
                links.append((j, float(prom_ov), float(body_ov)))
        bin_map[bin_idx] = links

    prom_weight = np.zeros(len(gene_ids), dtype=np.float64)
    body_weight = np.zeros(len(gene_ids), dtype=np.float64)
    for links in bin_map:
        for j, pw, bw in links:
            prom_weight[j] += pw
            body_weight[j] += bw
    diag = pd.DataFrame({"gene_id": gene_ids, "promoter_total_overlap": prom_weight, "body_total_overlap": body_weight})
    print(f"[MET map] bin-gene links={sum(len(x) for x in bin_map):,}; promoter genes={(prom_weight>0).sum():,}; body genes={(body_weight>0).sum():,}")
    return bin_map, gene_ids, diag


def aggregate_methylation_promoter_body(
    met_path: Path,
    genes: pd.DataFrame,
    output_dir: Path,
    chunk_size: int,
    min_bin_present_frac: float,
    min_bin_std: float,
    body_exclude_promoter: bool,
) -> Tuple[pd.Index, List[str], np.ndarray, np.ndarray, pd.DataFrame]:
    """
    从 bin-level methylation 聚合到 gene-level promoter/body。
    每个 bin 内先 median impute + minmax scale，再按 overlap length 加权到基因。
    """
    print("[MET] aggregating bins to promoter/body gene features...")
    met = ad.read_h5ad(met_path, backed="r")
    ids = met.obs_names.copy()
    n_cells, n_bins = met.shape

    bin_map, gene_ids, gene_diag = compute_bin_gene_weight_map(met.var_names, genes, body_exclude_promoter)

    prom_sum = np.zeros((n_cells, len(gene_ids)), dtype=np.float32)
    body_sum = np.zeros((n_cells, len(gene_ids)), dtype=np.float32)
    prom_w = np.zeros(len(gene_ids), dtype=np.float32)
    body_w = np.zeros(len(gene_ids), dtype=np.float32)
    min_present = max(1, math.ceil(min_bin_present_frac * n_cells))

    kept_bins = 0
    skipped_low_present = 0
    skipped_low_std = 0

    for start in range(0, n_bins, chunk_size):
        end = min(start + chunk_size, n_bins)
        active_local = [i for i, links in enumerate(bin_map[start:end]) if links]
        if not active_local:
            continue

        chunk = as_dense_float32(met.X[:, start:end])
        present = np.isfinite(chunk).sum(axis=0)

        for local_idx in active_local:
            global_idx = start + local_idx
            if present[local_idx] < min_present:
                skipped_low_present += 1
                continue
            col = chunk[:, local_idx].copy()
            finite = np.isfinite(col)
            median = np.nanmedian(col) if finite.any() else 0.0
            col[~finite] = median
            std = float(np.std(col))
            if std < min_bin_std:
                skipped_low_std += 1
                continue
            mn = float(np.min(col))
            mx = float(np.max(col))
            if mx > mn:
                col = (col - mn) / (mx - mn)
            else:
                col.fill(0.0)

            for j, pw, bw in bin_map[global_idx]:
                if pw > 0:
                    prom_sum[:, j] += col * float(pw)
                    prom_w[j] += float(pw)
                if bw > 0:
                    body_sum[:, j] += col * float(bw)
                    body_w[j] += float(bw)
            kept_bins += 1

        print(f"[MET] processed bins {start:,}-{end:,}; kept_bins_so_far={kept_bins:,}")

    met.file.close()

    prom = np.full_like(prom_sum, np.nan, dtype=np.float32)
    body = np.full_like(body_sum, np.nan, dtype=np.float32)
    keep_prom = prom_w > 0
    keep_body = body_w > 0
    prom[:, keep_prom] = prom_sum[:, keep_prom] / prom_w[keep_prom][None, :]
    body[:, keep_body] = body_sum[:, keep_body] / body_w[keep_body][None, :]

    diag = gene_diag.copy()
    diag["promoter_weight_after_qc"] = prom_w
    diag["body_weight_after_qc"] = body_w
    diag["has_promoter"] = keep_prom
    diag["has_body"] = keep_body
    diag["promoter_nan_fraction"] = np.mean(~np.isfinite(prom), axis=0)
    diag["body_nan_fraction"] = np.mean(~np.isfinite(body), axis=0)
    diag["promoter_variance"] = np.nanvar(prom, axis=0)
    diag["body_variance"] = np.nanvar(body, axis=0)

    np.save(output_dir / "met_promoter_methylation_gene_matrix.npy", prom.astype(np.float32))
    np.save(output_dir / "met_body_methylation_gene_matrix.npy", body.astype(np.float32))
    pd.Series(ids.astype(str), name="id").to_csv(output_dir / "met_cell_ids.csv", index=False)
    pd.Series(gene_ids, name="gene_id").to_csv(output_dir / "met_gene_ids_all.csv", index=False)
    diag.to_csv(output_dir / "met_gene_feature_diagnostics.csv", index=False)
    save_json(
        {
            "n_cells": int(n_cells),
            "n_bins": int(n_bins),
            "kept_bins": int(kept_bins),
            "skipped_low_present": int(skipped_low_present),
            "skipped_low_std": int(skipped_low_std),
            "min_bin_present_frac": float(min_bin_present_frac),
            "min_bin_std": float(min_bin_std),
            "body_exclude_promoter": bool(body_exclude_promoter),
        },
        output_dir / "met_aggregation_summary.json",
    )
    print(f"[MET] promoter matrix={prom.shape}; body matrix={body.shape}")
    return ids, gene_ids, prom.astype(np.float32), body.astype(np.float32), diag


# -----------------------------
# 3. Feature selection: HVG, RNA-MET correlation, and LightGBM
# -----------------------------

def impute_gene_matrix_by_median(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float32, copy=True)
    med = np.nanmedian(X, axis=0).astype(np.float32)
    med = np.where(np.isfinite(med), med, 0.0)
    rows, cols = np.where(~np.isfinite(X))
    if len(rows):
        X[rows, cols] = med[cols]
    return X


def fast_corr_columns(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    对应列计算 Pearson corr。
    X/Y shape: n_cells x n_genes
    """
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)
    denom = np.sqrt((X * X).sum(axis=0) * (Y * Y).sum(axis=0))
    corr = np.zeros(X.shape[1], dtype=np.float32)
    mask = denom > 1e-12
    corr[mask] = ((X[:, mask] * Y[:, mask]).sum(axis=0) / denom[mask]).astype(np.float32)
    return corr


def rank01(values: np.ndarray, zero_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    把任意分数转成 0~1 的百分位排名。
    zero_mask=True 的位置会被强制置 0，适合 LightGBM importance 中没有被使用的特征。
    """
    x = np.asarray(values, dtype=np.float64)
    x = np.where(np.isfinite(x), x, 0.0)
    if len(x) == 0:
        return x.astype(np.float32)
    if np.nanmax(x) <= np.nanmin(x):
        return np.zeros_like(x, dtype=np.float32)
    s = pd.Series(x).rank(pct=True, method="average").to_numpy(dtype=np.float32)
    if zero_mask is not None:
        s[np.asarray(zero_mask, dtype=bool)] = 0.0
    return s.astype(np.float32)


def standardize_pca_target(X: np.ndarray, n_components: int, random_state: int) -> Tuple[np.ndarray, float]:
    """
    LightGBM 的 target 不直接用几千个 gene，而是预测对方模态 PCA 后的 PCs。
    这样目标更低维、更稳定，也更符合“跨模态结构可预测性”的含义。
    """
    X = impute_gene_matrix_by_median(X)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    n_comp = min(int(n_components), X.shape[1], X.shape[0] - 1)
    if n_comp < 1:
        raise ValueError(f"LightGBM target PCs 太少：n_comp={n_comp}, shape={X.shape}")
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=random_state)
    Z = pca.fit_transform(X).astype(np.float32)
    return Z, float(np.sum(pca.explained_variance_ratio_))


def make_lgbm_regressor(args: argparse.Namespace, seed: int):
    """延迟导入 lightgbm，避免未使用 lgbm mode 时强依赖。"""
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError(
            "当前 gene-selection-mode 需要 lightgbm。请先运行：\n"
            "pip install lightgbm\n"
            "如果是在 conda 环境，也可以：conda install -c conda-forge lightgbm"
        ) from exc

    return lgb.LGBMRegressor(
        objective="regression",
        n_estimators=args.lgbm_n_estimators,
        learning_rate=args.lgbm_learning_rate,
        num_leaves=args.lgbm_num_leaves,
        max_depth=args.lgbm_max_depth,
        min_child_samples=args.lgbm_min_child_samples,
        subsample=args.lgbm_subsample,
        colsample_bytree=args.lgbm_colsample_bytree,
        reg_alpha=args.lgbm_reg_alpha,
        reg_lambda=args.lgbm_reg_lambda,
        random_state=seed,
        # LightGBM's native multithreaded Dataset construction can segfault in
        # this local Python 3.14 environment. We parallelize target PCs outside
        # the model instead, keeping each booster internally single-threaded.
        n_jobs=1,
        verbosity=-1,
    )


def aggregate_feature_importance_to_genes(feature_importance: np.ndarray, feature_to_gene: np.ndarray, n_genes: int) -> np.ndarray:
    """把 feature-level importance 累加回 gene-level。activity/body separate 时同一个 gene 会有两列特征。"""
    out = np.zeros(n_genes, dtype=np.float64)
    for f, g in enumerate(feature_to_gene):
        if 0 <= int(g) < n_genes:
            out[int(g)] += float(feature_importance[f])
    return out.astype(np.float32)


def crossfit_lgbm_gene_importance(
    X: np.ndarray,
    Y: np.ndarray,
    feature_to_gene: np.ndarray,
    n_genes: int,
    args: argparse.Namespace,
    task_name: str,
    output_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    K-fold cross-fitting LightGBM：
      - 每折只在 4/5 paired cells 上训练；
      - 在 1/5 paired cells 上验证跨模态预测 R²；
      - 记录该折 gain importance；
      - 最后把多折、多 target PC 的 gain importance 平均到 gene-level。
    """
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    feature_to_gene = np.asarray(feature_to_gene, dtype=np.int64)
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"{task_name}: X/Y 样本数不一致：{X.shape}, {Y.shape}")
    if X.shape[1] != len(feature_to_gene):
        raise ValueError(f"{task_name}: feature_to_gene 长度不匹配：X={X.shape}, map={len(feature_to_gene)}")

    n_splits = min(int(args.lgbm_n_folds), X.shape[0])
    if n_splits < 2:
        raise ValueError(f"{task_name}: paired cells 太少，无法 cross-fitting：n={X.shape[0]}")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=args.random_state)
    fold_gene_importances = []
    fold_rows = []
    oof_pred = np.full_like(Y, fill_value=np.nan, dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X), start=1):
        def fit_one_target(target_j: int) -> Tuple[int, np.ndarray, np.ndarray]:
            seed = int(args.random_state + 1000 * fold + target_j)
            model = make_lgbm_regressor(args, seed=seed)
            model.fit(X[tr_idx], Y[tr_idx, target_j])
            pred = model.predict(X[va_idx]).astype(np.float32)
            try:
                imp = model.booster_.feature_importance(importance_type=args.lgbm_importance_type)
            except Exception:
                imp = getattr(model, "feature_importances_", np.zeros(X.shape[1]))
            return target_j, pred, np.asarray(imp, dtype=np.float64)

        fold_feature_gain = np.zeros(X.shape[1], dtype=np.float64)
        fold_pred = np.zeros((len(va_idx), Y.shape[1]), dtype=np.float32)
        target_workers = max(1, min(int(args.lgbm_n_jobs), Y.shape[1]))
        with ThreadPoolExecutor(max_workers=target_workers) as pool:
            for target_j, pred, imp in pool.map(fit_one_target, range(Y.shape[1])):
                fold_pred[:, target_j] = pred
                fold_feature_gain += imp

        oof_pred[va_idx] = fold_pred
        fold_gene_gain = aggregate_feature_importance_to_genes(fold_feature_gain, feature_to_gene, n_genes)
        fold_gene_importances.append(fold_gene_gain)
        positive = np.where(fold_gene_gain > 0)[0]
        top_n = min(int(args.lgbm_stability_top_n), len(positive))
        top_genes = []
        if top_n > 0:
            top_genes = positive[np.argsort(fold_gene_gain[positive])[::-1][:top_n]].tolist()
        try:
            fold_r2 = float(r2_score(Y[va_idx], fold_pred, multioutput="uniform_average"))
        except Exception:
            fold_r2 = float("nan")
        fold_rows.append({
            "task": task_name,
            "fold": fold,
            "n_train": int(len(tr_idx)),
            "n_valid": int(len(va_idx)),
            "n_features": int(X.shape[1]),
            "n_target_pcs": int(Y.shape[1]),
            "valid_r2_mean": fold_r2,
            "top_gene_indices_json": json.dumps(top_genes),
        })
        print(f"[LGBM][{task_name}] fold {fold}/{n_splits}: valid_R2={fold_r2:.4f}, features={X.shape[1]}, targets={Y.shape[1]}")

    fold_imp = np.vstack(fold_gene_importances).astype(np.float32)
    mean_imp = fold_imp.mean(axis=0)
    stability = np.zeros(n_genes, dtype=np.float32)
    for imp in fold_imp:
        positive = np.where(imp > 0)[0]
        top_n = min(int(args.lgbm_stability_top_n), len(positive))
        if top_n > 0:
            top = positive[np.argsort(imp[positive])[::-1][:top_n]]
            stability[top] += 1.0
    stability /= float(n_splits)

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(output_dir / f"lgbm_crossfit_{task_name}_fold_metrics.csv", index=False)
    try:
        oof_r2 = float(r2_score(Y, oof_pred, multioutput="uniform_average"))
    except Exception:
        oof_r2 = float("nan")
    print(f"[LGBM][{task_name}] OOF_R2={oof_r2:.4f}")
    return mean_imp.astype(np.float32), stability.astype(np.float32), fold_df


def run_lgbm_crossfit_gene_scores(
    rna_pair: np.ndarray,
    prom_pair: np.ndarray,
    body_pair: np.ndarray,
    quality_ok: np.ndarray,
    hvg_mask: np.ndarray,
    corr_mask: np.ndarray,
    rna_var: np.ndarray,
    corr_score: np.ndarray,
    common_genes: List[str],
    output_dir: Path,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """
    生成 LightGBM 非线性 gene score。
    两个方向：
      A. RNA gene features -> MET promoter/body PCs
      B. MET promoter/body features -> RNA PCs
    最终把 HVG、Pearson、两个 LGBM 方向合并成 gene_score。
    """
    n_genes = len(common_genes)
    if args.gene_selection_mode == "lgbm":
        lgbm_pool_mask = quality_ok.copy()
    elif args.gene_selection_mode == "hvg_lgbm":
        lgbm_pool_mask = hvg_mask & quality_ok
    elif args.gene_selection_mode == "corr_lgbm":
        lgbm_pool_mask = corr_mask & quality_ok
    else:
        lgbm_pool_mask = (hvg_mask | corr_mask) & quality_ok

    pool_idx = np.where(lgbm_pool_mask)[0]
    if len(pool_idx) < 50:
        print(f"[LGBM][WARN] LGBM pool 只有 {len(pool_idx)} 个 gene，回退到 quality_ok。")
        pool_idx = np.where(quality_ok)[0]
    if len(pool_idx) < 50:
        raise ValueError(f"LGBM 可用 gene 太少：{len(pool_idx)}")

    print(f"[LGBM] gene_selection_mode={args.gene_selection_mode}; lgbm_pool_genes={len(pool_idx):,}; target_pcs={args.lgbm_target_pcs}")

    cached_diag = None
    cache_source_dir = getattr(args, "cache_source_dir", None) or output_dir
    cached_diag_path = cache_source_dir / "lgbm_gene_selection_diagnostics.csv"
    if getattr(args, "reuse_lgbm_diagnostics", False) and cached_diag_path.exists():
        cached_diag = pd.read_csv(cached_diag_path)
        cached_genes = cached_diag["gene_id"].astype(str).tolist()
        if cached_genes == list(common_genes):
            print(f"[LGBM] reusing cached crossfit importances: {cached_diag_path}")
            imp_a = cached_diag["lgbm_rna_to_met_gain"].to_numpy(dtype=np.float32)
            imp_b = cached_diag["lgbm_met_to_rna_gain"].to_numpy(dtype=np.float32)
            stab_a = cached_diag.get("lgbm_rna_to_met_stability", pd.Series(np.zeros(n_genes))).to_numpy(dtype=np.float32)
            stab_b = cached_diag.get("lgbm_met_to_rna_stability", pd.Series(np.zeros(n_genes))).to_numpy(dtype=np.float32)
            summary_path = cache_source_dir / "lgbm_crossfit_summary.json"
            cached_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
            met_target_var = float(cached_summary.get("met_target_pca_var_sum", float("nan")))
            rna_target_var = float(cached_summary.get("rna_target_pca_var_sum", float("nan")))
            folds_a_mean = float(cached_summary.get("rna_to_met_oof_r2_mean", float("nan")))
            folds_b_mean = float(cached_summary.get("met_to_rna_oof_r2_mean", float("nan")))
        else:
            print("[LGBM][WARN] cached diagnostics gene order mismatch; recomputing LightGBM crossfit.")
            cached_diag = None

    if cached_diag is None:
        # Task A：RNA gene expression -> MET promoter/body PCs
        X_a = impute_gene_matrix_by_median(rna_pair[:, pool_idx])
        X_a = StandardScaler().fit_transform(X_a).astype(np.float32)
        target_met_raw, _ = build_met_raw_features(prom_pair, body_pair, np.where(quality_ok)[0], args.met_feature_mode, args.body_weight)
        Y_a, met_target_var = standardize_pca_target(target_met_raw, args.lgbm_target_pcs, args.random_state)
        imp_a, stab_a, folds_a = crossfit_lgbm_gene_importance(
            X_a, Y_a, feature_to_gene=pool_idx, n_genes=n_genes, args=args,
            task_name="rna_to_met", output_dir=output_dir,
        )

        # Task B：MET promoter/body gene features -> RNA PCs
        X_b, _ = build_met_raw_features(prom_pair, body_pair, pool_idx, args.met_feature_mode, args.body_weight)
        X_b = StandardScaler().fit_transform(X_b).astype(np.float32)
        repeat_factor = X_b.shape[1] // len(pool_idx)
        if repeat_factor * len(pool_idx) == X_b.shape[1]:
            feature_to_gene_b = np.tile(pool_idx, repeat_factor)
        else:
            feature_to_gene_b = np.resize(pool_idx, X_b.shape[1])
        Y_b, rna_target_var = standardize_pca_target(rna_pair[:, np.where(quality_ok)[0]], args.lgbm_target_pcs, args.random_state + 17)
        imp_b, stab_b, folds_b = crossfit_lgbm_gene_importance(
            X_b, Y_b, feature_to_gene=feature_to_gene_b, n_genes=n_genes, args=args,
            task_name="met_to_rna", output_dir=output_dir,
        )
        folds_a_mean = float(folds_a["valid_r2_mean"].mean())
        folds_b_mean = float(folds_b["valid_r2_mean"].mean())
    else:
        folds_a = folds_b = None

    hvg_rank_score = rank01(rna_var)
    corr_rank_score = rank01(corr_score)
    lgbm_a_score = rank01(imp_a, zero_mask=imp_a <= 0)
    lgbm_b_score = rank01(imp_b, zero_mask=imp_b <= 0)
    gene_score = (
        args.lgbm_weight_hvg * hvg_rank_score
        + args.lgbm_weight_corr * corr_rank_score
        + args.lgbm_weight_rna_to_met * lgbm_a_score
        + args.lgbm_weight_met_to_rna * lgbm_b_score
    ).astype(np.float32)
    gene_score = np.where(quality_ok, gene_score, 0.0).astype(np.float32)

    diag = pd.DataFrame({
        "gene_id": common_genes,
        "quality_ok": quality_ok,
        "is_hvg": hvg_mask,
        "is_corr_top": corr_mask,
        "in_lgbm_pool": lgbm_pool_mask,
        "rna_variance": rna_var,
        "corr_score": corr_score,
        "hvg_rank_score": hvg_rank_score,
        "corr_rank_score": corr_rank_score,
        "lgbm_rna_to_met_gain": imp_a,
        "lgbm_met_to_rna_gain": imp_b,
        "lgbm_rna_to_met_rank_score": lgbm_a_score,
        "lgbm_met_to_rna_rank_score": lgbm_b_score,
        "lgbm_rna_to_met_stability": stab_a,
        "lgbm_met_to_rna_stability": stab_b,
        "lgbm_stability_mean": 0.5 * (stab_a + stab_b),
        "lgbm_gene_score": gene_score,
    })
    diag.to_csv(output_dir / "lgbm_gene_selection_diagnostics.csv", index=False)
    save_json(
        {
            "lgbm_pool_genes": int(len(pool_idx)),
            "lgbm_target_pcs": int(args.lgbm_target_pcs),
            "met_target_pca_var_sum": met_target_var,
            "rna_target_pca_var_sum": rna_target_var,
            "rna_to_met_oof_r2_mean": folds_a_mean,
            "met_to_rna_oof_r2_mean": folds_b_mean,
            "reused_lgbm_diagnostics": bool(cached_diag is not None),
            "cache_source_dir": str(cache_source_dir),
            "weights": {
                "hvg": float(args.lgbm_weight_hvg),
                "corr": float(args.lgbm_weight_corr),
                "rna_to_met": float(args.lgbm_weight_rna_to_met),
                "met_to_rna": float(args.lgbm_weight_met_to_rna),
            },
        },
        output_dir / "lgbm_crossfit_summary.json",
    )
    return diag


def build_met_raw_features(
    prom_meth: np.ndarray,
    body_meth: np.ndarray,
    selected_idx: np.ndarray,
    mode: str,
    body_weight: float,
) -> Tuple[np.ndarray, List[str]]:
    prom = impute_gene_matrix_by_median(prom_meth[:, selected_idx])
    body = impute_gene_matrix_by_median(body_meth[:, selected_idx])

    if mode == "promoter_methylation":
        return prom, ["promoter_methylation"]
    if mode == "promoter_activity":
        return 1.0 - prom, ["promoter_activity"]
    if mode == "body_methylation":
        return body, ["body_methylation"]
    if mode == "activity_body_separate":
        return np.hstack([1.0 - prom, body_weight * body]).astype(np.float32), ["promoter_activity", f"{body_weight:g}*body_methylation"]
    if mode == "methylation_body_separate":
        return np.hstack([prom, body_weight * body]).astype(np.float32), ["promoter_methylation", f"{body_weight:g}*body_methylation"]
    if mode == "activity_body_weighted_sum":
        return ((1.0 - prom) + body_weight * body).astype(np.float32), ["promoter_activity_plus_body"]
    raise ValueError(f"未知 met-feature-mode: {mode}")


def select_genes_and_make_pca(
    rna_ids: pd.Index,
    rna_gene_matrix: np.ndarray,
    met_ids: pd.Index,
    prom_meth: np.ndarray,
    body_meth: np.ndarray,
    common_genes: List[str],
    output_dir: Path,
    args: argparse.Namespace,
) -> Tuple[pd.Index, np.ndarray, pd.Index, np.ndarray, List[str], pd.DataFrame]:
    """
    选择 genes 并分别对 RNA/MET 原始特征做 PCA。
    """
    print("[Feature] selecting genes by RNA HVG and RNA-MET correlation...")
    rna_pos = {cid: i for i, cid in enumerate(rna_ids.astype(str))}
    met_pos = {cid: i for i, cid in enumerate(met_ids.astype(str))}
    paired_ids = pd.Index(sorted(set(rna_pos).intersection(met_pos)))
    r_idx = np.array([rna_pos[c] for c in paired_ids], dtype=np.int64)
    m_idx = np.array([met_pos[c] for c in paired_ids], dtype=np.int64)

    # 基本质量过滤：promoter 必须有足够方差；body 只有在使用 body 模式时强制。
    prom_ok = np.isfinite(prom_meth).mean(axis=0) >= (1.0 - args.max_gene_nan_frac)
    prom_ok &= np.nanvar(prom_meth, axis=0) >= args.min_gene_variance

    needs_body = "body" in args.met_feature_mode
    body_ok = np.isfinite(body_meth).mean(axis=0) >= (1.0 - args.max_gene_nan_frac)
    body_ok &= np.nanvar(body_meth, axis=0) >= args.min_gene_variance

    quality_ok = prom_ok & (body_ok if needs_body and args.require_body_feature else True)

    rna_var = np.var(rna_gene_matrix, axis=0)
    hvg_order = np.argsort(rna_var)[::-1]
    hvg_mask = np.zeros(len(common_genes), dtype=bool)
    hvg_mask[hvg_order[: min(args.n_hvg, len(hvg_order))]] = True

    # correlation 用 promoter activity 和 body methylation 两个信号的 max abs
    rna_pair = rna_gene_matrix[r_idx]
    prom_pair = impute_gene_matrix_by_median(prom_meth[m_idx])
    body_pair = impute_gene_matrix_by_median(body_meth[m_idx])

    corr_activity = fast_corr_columns(rna_pair, 1.0 - prom_pair)
    corr_prom_meth = fast_corr_columns(rna_pair, prom_pair)
    corr_body = fast_corr_columns(rna_pair, body_pair)
    corr_score = np.maximum(np.abs(corr_activity), np.abs(corr_body))

    corr_order = np.argsort(corr_score)[::-1]
    corr_mask = np.zeros(len(common_genes), dtype=bool)
    corr_mask[corr_order[: min(args.corr_top_n, len(corr_order))]] = True
    corr_mask &= corr_score >= args.corr_min_abs

    lgbm_diag = None
    if args.gene_selection_mode in {"lgbm", "hvg_lgbm", "corr_lgbm", "hvg_corr_lgbm", "union_hvg_corr_lgbm"}:
        lgbm_diag = run_lgbm_crossfit_gene_scores(
            rna_pair=rna_pair,
            prom_pair=prom_pair,
            body_pair=body_pair,
            quality_ok=quality_ok,
            hvg_mask=hvg_mask,
            corr_mask=corr_mask,
            rna_var=rna_var,
            corr_score=corr_score,
            common_genes=common_genes,
            output_dir=output_dir,
            args=args,
        )
        lgbm_gene_score = lgbm_diag["lgbm_gene_score"].to_numpy(dtype=np.float32)
        lgbm_top_mask = np.zeros(len(common_genes), dtype=bool)
        lgbm_candidates = np.where(quality_ok & (lgbm_gene_score > 0))[0]
        lgbm_candidates = lgbm_candidates[np.argsort(lgbm_gene_score[lgbm_candidates])[::-1]]
        lgbm_top_mask[lgbm_candidates[: min(args.lgbm_top_n, len(lgbm_candidates))]] = True

        if args.gene_selection_mode == "lgbm":
            base_mask = quality_ok & (lgbm_gene_score > 0)
        elif args.gene_selection_mode == "hvg_lgbm":
            base_mask = hvg_mask & quality_ok
        elif args.gene_selection_mode == "corr_lgbm":
            base_mask = corr_mask & quality_ok
        elif args.gene_selection_mode == "hvg_corr_lgbm":
            base_mask = hvg_mask & corr_mask & quality_ok
            if base_mask.sum() < args.min_selected_genes:
                print(f"[Feature][WARN] hvg_corr_lgbm base only {base_mask.sum()} genes; fallback to HVG ∩ quality ranked by LGBM gene_score.")
                base_mask = hvg_mask & quality_ok
        elif args.gene_selection_mode == "union_hvg_corr_lgbm":
            base_mask = (hvg_mask | corr_mask | lgbm_top_mask) & quality_ok
        else:
            raise ValueError(f"未知 gene-selection-mode: {args.gene_selection_mode}")

        candidates = np.where(base_mask)[0]
        if len(candidates) < args.min_selected_genes:
            print(f"[Feature][WARN] LGBM mode candidate genes only {len(candidates)}; fallback to quality_ok ranked by LGBM gene_score.")
            candidates = np.where(quality_ok & (lgbm_gene_score > 0))[0]
        candidates = candidates[np.argsort(lgbm_gene_score[candidates])[::-1]]
        target_n = min(max(args.min_selected_genes, args.lgbm_top_n), len(candidates))
        selected_idx = candidates[:target_n]
        select_mask = np.zeros(len(common_genes), dtype=bool)
        select_mask[selected_idx] = True
    elif args.gene_selection_mode == "hvg":
        select_mask = hvg_mask & quality_ok
    elif args.gene_selection_mode == "corr":
        select_mask = corr_mask & quality_ok
    elif args.gene_selection_mode == "hvg_corr":
        select_mask = hvg_mask & corr_mask & quality_ok
        if select_mask.sum() < args.min_selected_genes:
            print(f"[Feature][WARN] hvg_corr selected only {select_mask.sum()} genes; fallback to HVG ∩ quality then top corr.")
            base_mask = hvg_mask & quality_ok
            candidates = np.where(base_mask)[0]
            candidates = candidates[np.argsort(corr_score[candidates])[::-1]]
            select_mask = np.zeros(len(common_genes), dtype=bool)
            select_mask[candidates[: min(max(args.min_selected_genes, args.corr_top_n), len(candidates))]] = True
    elif args.gene_selection_mode == "union_hvg_corr":
        select_mask = (hvg_mask | corr_mask) & quality_ok
        if select_mask.sum() > args.max_selected_genes:
            candidates = np.where(select_mask)[0]
            # 优先 corr，再 HVG variance
            rank_score = corr_score[candidates] + 0.05 * (rna_var[candidates] / (np.max(rna_var) + 1e-12))
            candidates = candidates[np.argsort(rank_score)[::-1]]
            new_mask = np.zeros(len(common_genes), dtype=bool)
            new_mask[candidates[: args.max_selected_genes]] = True
            select_mask = new_mask
    else:
        raise ValueError(f"未知 gene-selection-mode: {args.gene_selection_mode}")

    selected_idx = np.where(select_mask)[0]

    if len(selected_idx) < 50:
        raise ValueError(f"选择 gene 太少：{len(selected_idx)}。请降低 corr-min-abs 或改 gene-selection-mode。")

    selected_genes = [common_genes[i] for i in selected_idx]
    gene_diag = pd.DataFrame({
        "gene_id": common_genes,
        "rna_variance": rna_var,
        "promoter_quality_ok": prom_ok,
        "body_quality_ok": body_ok,
        "quality_ok": quality_ok,
        "is_hvg": hvg_mask,
        "is_corr_top": corr_mask,
        "corr_activity": corr_activity,
        "corr_promoter_methylation": corr_prom_meth,
        "corr_body_methylation": corr_body,
        "corr_score": corr_score,
        "selected": select_mask,
    })
    if lgbm_diag is not None:
        lgbm_cols = [c for c in lgbm_diag.columns if c != "gene_id" and c not in gene_diag.columns]
        gene_diag = gene_diag.merge(lgbm_diag[["gene_id", *lgbm_cols]], on="gene_id", how="left")
    gene_diag.to_csv(output_dir / "feature_gene_selection_diagnostics.csv", index=False)
    pd.Series(selected_genes, name="gene_id").to_csv(output_dir / "selected_genes_feature_optimized.csv", index=False)

    X_rna_raw = rna_gene_matrix[:, selected_idx].astype(np.float32)
    X_met_raw, met_feature_desc = build_met_raw_features(prom_meth, body_meth, selected_idx, args.met_feature_mode, args.body_weight)

    # PCA 前标准化
    X_rna_scaled = StandardScaler().fit_transform(X_rna_raw).astype(np.float32)
    X_met_scaled = StandardScaler().fit_transform(X_met_raw).astype(np.float32)

    n_rna_pcs = min(args.n_pcs, X_rna_scaled.shape[1], X_rna_scaled.shape[0] - 1)
    n_met_pcs = min(args.n_pcs, X_met_scaled.shape[1], X_met_scaled.shape[0] - 1)
    if n_rna_pcs != args.n_pcs or n_met_pcs != args.n_pcs:
        raise ValueError(f"n_pcs={args.n_pcs} 太大：RNA可用{n_rna_pcs}, MET可用{n_met_pcs}")

    rna_pca_model = PCA(n_components=args.n_pcs, svd_solver="randomized", random_state=args.random_state)
    met_pca_model = PCA(n_components=args.n_pcs, svd_solver="randomized", random_state=args.random_state)
    rna_pcs = rna_pca_model.fit_transform(X_rna_scaled).astype(np.float32)
    met_pcs = met_pca_model.fit_transform(X_met_scaled).astype(np.float32)

    save_matrix_csv(output_dir / "rna_pca.csv", rna_ids, rna_pcs, "PC")
    save_matrix_csv(output_dir / "met_pca.csv", met_ids, met_pcs, "PC")
    save_json(
        {
            "n_common_genes": int(len(common_genes)),
            "n_selected_genes": int(len(selected_genes)),
            "gene_selection_mode": args.gene_selection_mode,
            "n_hvg": int(args.n_hvg),
            "corr_top_n": int(args.corr_top_n),
            "corr_min_abs": float(args.corr_min_abs),
            "met_feature_mode": args.met_feature_mode,
            "met_feature_desc": met_feature_desc,
            "rna_pca_var_sum": float(np.sum(rna_pca_model.explained_variance_ratio_)),
            "met_pca_var_sum": float(np.sum(met_pca_model.explained_variance_ratio_)),
            "paired_cells_for_corr": int(len(paired_ids)),
        },
        output_dir / "feature_optimization_summary.json",
    )
    print(f"[Feature] selected_genes={len(selected_genes):,}; RNA PCs={rna_pcs.shape}; MET PCs={met_pcs.shape}; MET features={X_met_raw.shape[1]}")
    return rna_ids, np.ascontiguousarray(rna_pcs), met_ids, np.ascontiguousarray(met_pcs), selected_genes, gene_diag


def preprocess_or_load(args: argparse.Namespace) -> Tuple[pd.Index, np.ndarray, pd.Index, np.ndarray, List[str]]:
    cache_source_dir = getattr(args, "cache_source_dir", None) or args.output_dir
    required = ["rna_pca.csv", "met_pca.csv", "selected_genes_feature_optimized.csv"]
    if args.gene_selection_mode in {"lgbm", "hvg_lgbm", "corr_lgbm", "hvg_corr_lgbm", "union_hvg_corr_lgbm"}:
        # 防止误复用旧的非 LGBM PCA；只有该目录确实已有 LGBM 诊断文件时才允许复用。
        required.append("lgbm_gene_selection_diagnostics.csv")
    if args.reuse_preprocessed and all((args.output_dir / x).exists() for x in required):
        print("[Preprocess] reusing cached feature-optimized PCA files...")
        rna_df = pd.read_csv(args.output_dir / "rna_pca.csv", index_col=0)
        met_df = pd.read_csv(args.output_dir / "met_pca.csv", index_col=0)
        genes = pd.read_csv(args.output_dir / "selected_genes_feature_optimized.csv")["gene_id"].astype(str).tolist()
        return pd.Index(rna_df.index.astype(str)), rna_df.to_numpy(dtype=np.float32), pd.Index(met_df.index.astype(str)), met_df.to_numpy(dtype=np.float32), genes

    rna_ids, rna_gene_ids, gene_to_cols, X_rna_full = load_normalized_rna_gene_matrix(args.rna)

    cached_met = [
        cache_source_dir / "met_promoter_methylation_gene_matrix.npy",
        cache_source_dir / "met_body_methylation_gene_matrix.npy",
        cache_source_dir / "met_cell_ids.csv",
        cache_source_dir / "met_gene_ids_all.csv",
    ]
    if all(path.exists() for path in cached_met):
        print("[Preprocess] reusing cached promoter/body methylation gene matrices...")
        prom_meth = np.load(cached_met[0]).astype(np.float32)
        body_meth = np.load(cached_met[1]).astype(np.float32)
        met_ids = pd.Index(pd.read_csv(cached_met[2])["id"].astype(str))
        met_gene_ids = pd.read_csv(cached_met[3])["gene_id"].astype(str).tolist()
    else:
        genes_ann = load_gene_annotation(args.gencode_bed, set(rna_gene_ids), args.promoter_window)
        met_ids, met_gene_ids, prom_meth, body_meth, met_diag = aggregate_methylation_promoter_body(
            args.met,
            genes_ann,
            args.output_dir,
            args.met_chunk_size,
            args.min_bin_present_frac,
            args.min_bin_std,
            args.body_exclude_promoter,
        )

    common_genes = sorted(set(rna_gene_ids).intersection(met_gene_ids))
    print(f"[Preprocess] common RNA/MET genes before quality/corr filter={len(common_genes):,}")

    rna_gene_matrix = build_rna_gene_matrix(X_rna_full, gene_to_cols, common_genes)
    met_pos = {gid: i for i, gid in enumerate(met_gene_ids)}
    prom_common = prom_meth[:, [met_pos[g] for g in common_genes]]
    body_common = body_meth[:, [met_pos[g] for g in common_genes]]

    del X_rna_full, prom_meth, body_meth
    gc.collect()

    return select_genes_and_make_pca(
        rna_ids,
        rna_gene_matrix,
        met_ids,
        prom_common,
        body_common,
        common_genes,
        args.output_dir,
        args,
    )[:5]


# -----------------------------
# 4. Shared/private model and training
# -----------------------------

class EncoderBranch(nn.Module):
    def __init__(self, input_dim: int, feature_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, feature_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SharedPrivateAE(nn.Module):
    def __init__(self, input_dim: int, feature_dim: int) -> None:
        super().__init__()
        self.shared = EncoderBranch(input_dim, feature_dim)
        self.private = EncoderBranch(input_dim, feature_dim)
        self.decoder = nn.Sequential(
            nn.Linear(2 * feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shared = self.shared(x)
        private = self.private(x)
        recon = self.decoder(torch.cat([shared, private], dim=1))
        return shared, private, recon


def clip_loss(a: torch.Tensor, b: torch.Tensor, temperature: float) -> torch.Tensor:
    if a.shape[0] < 2:
        return torch.tensor(0.0, device=a.device)
    a = F.normalize(a, p=2, dim=1)
    b = F.normalize(b, p=2, dim=1)
    logits = a @ b.T / temperature
    labels = torch.arange(a.shape[0], device=a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def decoupling_loss(shared: torch.Tensor, private: torch.Tensor) -> torch.Tensor:
    shared = F.normalize(shared, p=2, dim=1)
    private = F.normalize(private, p=2, dim=1)
    return torch.abs(torch.sum(shared * private, dim=1)).mean()


def covariance_matrix(x: torch.Tensor) -> torch.Tensor:
    if x.shape[0] < 2:
        return torch.zeros((x.shape[1], x.shape[1]), device=x.device, dtype=x.dtype)
    centered = x - x.mean(dim=0, keepdim=True)
    return centered.T @ centered / (x.shape[0] - 1)


def batch_prototype_alignment(r_private: torch.Tensor, m_private: torch.Tensor, labels: torch.Tensor, proto_temperature: float) -> torch.Tensor:
    unique = labels.unique(sorted=True)
    r_protos, m_protos, losses = [], [], []
    for label in unique:
        mask = labels == label
        if int(mask.sum()) == 0:
            continue
        r_group = r_private[mask]
        m_group = m_private[mask]
        r_center = r_group.mean(dim=0)
        m_center = m_group.mean(dim=0)
        r_protos.append(r_center)
        m_protos.append(m_center)
        losses.append(F.mse_loss(r_center, m_center) + F.mse_loss(covariance_matrix(r_group), covariance_matrix(m_group)))
    if not losses:
        return torch.tensor(0.0, device=r_private.device)
    r_proto = torch.stack(r_protos)
    m_proto = torch.stack(m_protos)
    r_to_m = F.softmax(-torch.cdist(r_private, m_proto).pow(2) / proto_temperature, dim=1)
    m_to_r = F.softmax(-torch.cdist(m_private, r_proto).pow(2) / proto_temperature, dim=1)
    soft = 0.5 * (F.mse_loss(r_private, r_to_m @ m_proto) + F.mse_loss(m_private, m_to_r @ r_proto))
    return torch.stack(losses).mean() + soft


def mmd_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if x.shape[0] < 2 or y.shape[0] < 2:
        return torch.tensor(0.0, device=x.device)
    x = F.normalize(x, p=2, dim=1)
    y = F.normalize(y, p=2, dim=1)
    xx = torch.cdist(x, x).pow(2)
    yy = torch.cdist(y, y).pow(2)
    xy = torch.cdist(x, y).pow(2)
    vals = []
    for sigma in (0.5, 1.0, 2.0, 4.0):
        gamma = 1.0 / (2.0 * sigma * sigma)
        vals.append(torch.exp(-gamma * xx).mean() + torch.exp(-gamma * yy).mean() - 2.0 * torch.exp(-gamma * xy).mean())
    return torch.stack(vals).mean()


def make_loader(*arrays: np.ndarray, batch_size: int, shuffle: bool = True) -> DataLoader:
    tensors = [torch.from_numpy(np.require(a, requirements=["C", "W"])) for a in arrays]
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle, drop_last=False)


def cycle(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def make_joint_pseudo_labels(
    rna_ids: pd.Index,
    rna_pcs: np.ndarray,
    met_ids: pd.Index,
    met_pcs: np.ndarray,
    output_dir: Path,
    n_neighbors: int,
    resolution: float,
) -> pd.Series:
    print("[Pseudo] computing joint paired-cell pseudo-labels...")
    rna_pos = {cid: i for i, cid in enumerate(rna_ids.astype(str))}
    met_pos = {cid: i for i, cid in enumerate(met_ids.astype(str))}
    paired_ids = pd.Index(sorted(set(rna_pos).intersection(met_pos)))
    X_joint = np.hstack([
        rna_pcs[[rna_pos[c] for c in paired_ids]],
        met_pcs[[met_pos[c] for c in paired_ids]],
    ])
    n_comp = min(50, X_joint.shape[1], X_joint.shape[0] - 1)
    X_joint = PCA(n_components=n_comp, random_state=SEED).fit_transform(X_joint).astype(np.float32)
    adata = ad.AnnData(X=X_joint)
    adata.obs_names = paired_ids.astype(str)
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, metric="cosine", use_rep="X", random_state=SEED)
    sc.tl.leiden(adata, resolution=resolution, random_state=SEED, key_added="pseudo_label", flavor="leidenalg")
    labels = adata.obs["pseudo_label"].astype(int)
    labels.rename("pseudo_label").to_csv(output_dir / "joint_pseudo_labels.csv", index_label="id")
    print(f"[Pseudo] clusters={labels.nunique()}; paired_cells={len(labels)}")
    return labels


@dataclass
class TrainHistory:
    best_val_recon: float
    stopped_epoch: int
    final_train_loss: float


def train_models(
    rna_ids: pd.Index,
    rna_pcs: np.ndarray,
    met_ids: pd.Index,
    met_pcs: np.ndarray,
    labels: pd.Series,
    args: argparse.Namespace,
) -> Tuple[SharedPrivateAE, SharedPrivateAE, TrainHistory]:
    rna_pos = {cid: i for i, cid in enumerate(rna_ids.astype(str))}
    met_pos = {cid: i for i, cid in enumerate(met_ids.astype(str))}
    paired_ids = np.asarray(sorted(set(rna_pos).intersection(met_pos)))
    paired_labels = labels.loc[paired_ids].to_numpy(dtype=np.int64)
    train_ids, val_ids = train_test_split(
        paired_ids,
        test_size=args.val_fraction,
        random_state=SEED,
        stratify=paired_labels if len(np.unique(paired_labels)) > 1 else None,
    )

    def paired_arrays(ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            rna_pcs[[rna_pos[c] for c in ids]],
            met_pcs[[met_pos[c] for c in ids]],
            labels.loc[ids].to_numpy(dtype=np.int64),
        )

    train_rna, train_met, train_lab = paired_arrays(train_ids)
    val_rna, val_met, _ = paired_arrays(val_ids)
    print(f"[Train] paired train={len(train_ids)}; val={len(val_ids)}; RNA-only={len(rna_ids)-len(paired_ids)}; MET-only={len(met_ids)-len(paired_ids)}")

    pair_loader = make_loader(train_rna, train_met, train_lab, batch_size=args.batch_size, shuffle=True)
    rna_loader = make_loader(rna_pcs, batch_size=args.unpaired_batch_size, shuffle=True)
    met_loader = make_loader(met_pcs, batch_size=args.unpaired_batch_size, shuffle=True)
    pair_iter, rna_iter, met_iter = cycle(pair_loader), cycle(rna_loader), cycle(met_loader)
    steps = max(1, math.ceil(len(train_ids) / args.batch_size))

    device = get_device() if args.device == "auto" else torch.device(args.device)
    print(f"[Train] device={device}")
    rna_model = SharedPrivateAE(args.n_pcs, args.feature_dim).to(device)
    met_model = SharedPrivateAE(args.n_pcs, args.feature_dim).to(device)
    opt = torch.optim.Adam(list(rna_model.parameters()) + list(met_model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=args.lr_patience)

    val_rna_t = torch.from_numpy(np.ascontiguousarray(val_rna)).to(device=device, dtype=torch.float32)
    val_met_t = torch.from_numpy(np.ascontiguousarray(val_met)).to(device=device, dtype=torch.float32)

    best_state = None
    best_val = float("inf")
    stale = 0
    final_loss = float("nan")
    stopped_epoch = args.epochs
    history_rows = []

    for epoch in range(1, args.epochs + 1):
        rna_model.train(); met_model.train()
        losses = []
        for _ in range(steps):
            xr, xm, y = next(pair_iter)
            (xr_all,) = next(rna_iter)
            (xm_all,) = next(met_iter)
            xr = xr.to(device=device, dtype=torch.float32)
            xm = xm.to(device=device, dtype=torch.float32)
            y = y.to(device=device, dtype=torch.long)
            xr_all = xr_all.to(device=device, dtype=torch.float32)
            xm_all = xm_all.to(device=device, dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            rs, rp, rr = rna_model(xr)
            ms, mp, mr = met_model(xm)
            rs_all, rp_all, rr_all = rna_model(xr_all)
            ms_all, mp_all, mr_all = met_model(xm_all)

            recon = F.mse_loss(rr, xr) + F.mse_loss(mr, xm) + 0.5 * (F.mse_loss(rr_all, xr_all) + F.mse_loss(mr_all, xm_all))
            dec = torch.stack([decoupling_loss(rs, rp), decoupling_loss(ms, mp), decoupling_loss(rs_all, rp_all), decoupling_loss(ms_all, mp_all)]).mean()
            private_proto = batch_prototype_alignment(rp, mp, y, args.proto_temperature)
            private_contrast = clip_loss(rp, mp, args.temperature)
            private = args.private_proto_weight * private_proto + args.private_contrast_weight * private_contrast
            common = args.common_mse_weight * F.mse_loss(rs, ms) + args.common_mmd_weight * mmd_loss(rs_all, ms_all)
            loss = args.lambda_recon * recon + args.lambda_decouple * dec + args.lambda_private * private + args.lambda_common * common
            loss.backward()
            nn.utils.clip_grad_norm_(list(rna_model.parameters()) + list(met_model.parameters()), args.grad_clip)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        rna_model.eval(); met_model.eval()
        with torch.no_grad():
            _, _, vr = rna_model(val_rna_t)
            _, _, vm = met_model(val_met_t)
            val_recon = float((F.mse_loss(vr, val_rna_t) + F.mse_loss(vm, val_met_t)).detach().cpu())
        scheduler.step(val_recon)
        final_loss = float(np.mean(losses))
        lr = opt.param_groups[0]["lr"]
        history_rows.append({"epoch": epoch, "train_loss": final_loss, "val_recon": val_recon, "lr": lr})

        if val_recon < best_val - args.early_stop_delta:
            best_val = val_recon
            stale = 0
            best_state = {
                "rna": {k: v.detach().cpu().clone() for k, v in rna_model.state_dict().items()},
                "met": {k: v.detach().cpu().clone() for k, v in met_model.state_dict().items()},
            }
        else:
            stale += 1

        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            print(f"[Train] epoch {epoch:03d}/{args.epochs} loss={final_loss:.4f} val_recon={val_recon:.4f} lr={lr:.2e}")

        if epoch >= args.min_epochs and stale >= args.patience:
            stopped_epoch = epoch
            print(f"[Train] early stopping epoch={epoch}; best_val_recon={best_val:.4f}")
            break

    if best_state is not None:
        rna_model.load_state_dict(best_state["rna"])
        met_model.load_state_dict(best_state["met"])

    pd.DataFrame(history_rows).to_csv(args.output_dir / "training_history.csv", index=False)
    return rna_model, met_model, TrainHistory(best_val_recon=best_val, stopped_epoch=stopped_epoch, final_train_loss=final_loss)


@torch.no_grad()
def encode_model_parts(model: SharedPrivateAE, pcs: np.ndarray, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    device = next(model.parameters()).device
    loader = make_loader(pcs, batch_size=batch_size, shuffle=False)
    shared_list, private_list, emb_list = [], [], []
    for (xb,) in loader:
        xb = xb.to(device=device, dtype=torch.float32)
        shared, private, _ = model(xb)
        emb = F.normalize(torch.cat([shared, private], dim=1), p=2, dim=1)
        shared_list.append(F.normalize(shared, p=2, dim=1).detach().cpu().numpy())
        private_list.append(F.normalize(private, p=2, dim=1).detach().cpu().numpy())
        emb_list.append(emb.detach().cpu().numpy())
    return (
        np.vstack(shared_list).astype(np.float32),
        np.vstack(private_list).astype(np.float32),
        np.vstack(emb_list).astype(np.float32),
    )


def build_unified_embeddings(
    rna_ids: pd.Index,
    rna_emb: np.ndarray,
    met_ids: pd.Index,
    met_emb: np.ndarray,
    output_dir: Path,
    paired_weight: float = 0.5,
) -> Tuple[pd.Index, np.ndarray]:
    rna_pos = {cid: i for i, cid in enumerate(rna_ids.astype(str))}
    met_pos = {cid: i for i, cid in enumerate(met_ids.astype(str))}
    union_ids = pd.Index(sorted(set(rna_pos).union(met_pos)))
    unified = np.empty((len(union_ids), rna_emb.shape[1]), dtype=np.float32)
    for i, cid in enumerate(union_ids):
        if cid in rna_pos and cid in met_pos:
            emb = paired_weight * rna_emb[rna_pos[cid]] + (1.0 - paired_weight) * met_emb[met_pos[cid]]
        elif cid in rna_pos:
            emb = rna_emb[rna_pos[cid]]
        else:
            emb = met_emb[met_pos[cid]]
        norm = np.linalg.norm(emb)
        unified[i] = emb / norm if norm > 0 else emb
    save_matrix_csv(output_dir / "unified_embeddings.csv", union_ids, unified, "Z")
    print(f"[Embed] unified saved: {unified.shape}")
    return union_ids, unified


def run_fixed_leiden(
    ids: pd.Index,
    unified: np.ndarray,
    output_dir: Path,
    n_pcs: int,
    n_neighbors: int,
    resolution: float,
    metric: str,
    random_state: int,
    expected_clusters: int,
) -> Tuple[Path, int]:
    print(f"[Leiden] fixed run: pc{n_pcs}, n_neighbors={n_neighbors}, resolution={resolution}")
    adata = ad.AnnData(X=unified.astype(np.float32))
    adata.obs_names = ids.astype(str)
    adata.obsm["X_unified"] = unified.astype(np.float32)
    sc.pp.neighbors(
        adata,
        n_neighbors=int(n_neighbors),
        metric=metric,
        use_rep="X_unified",
        random_state=random_state,
    )
    sc.tl.leiden(
        adata,
        resolution=float(resolution),
        random_state=random_state,
        key_added="cluster",
        flavor="leidenalg",
    )
    labels = adata.obs["cluster"].astype(str).to_numpy()
    n_clusters = len(set(labels))
    stem = f"pc{n_pcs}_n{n_neighbors}_r{fmt_float(resolution)}_k{n_clusters}"
    out_path = output_dir / f"submission_{stem}.csv"
    pd.DataFrame({"id": ids.astype(str), "cluster": labels}).to_csv(out_path, index=False)
    pd.DataFrame({"id": ids.astype(str), "cluster": labels}).to_csv(output_dir / "submission.csv", index=False)
    save_json(
        {
            "n_pcs": int(n_pcs),
            "n_neighbors": int(n_neighbors),
            "resolution": float(resolution),
            "metric": metric,
            "random_state": int(random_state),
            "n_clusters": int(n_clusters),
            "submission_file": str(out_path),
            "submission_alias": str(output_dir / "submission.csv"),
        },
        output_dir / "fixed_leiden_summary.json",
    )
    print(f"[Leiden] clusters={n_clusters}; saved={out_path}")
    if expected_clusters > 0 and n_clusters != expected_clusters:
        raise RuntimeError(
            f"Expected k={expected_clusters}, but Leiden produced k={n_clusters}. "
            "Check package versions, random seed, or input files."
        )
    return out_path, n_clusters


def save_latents(
    output_dir: Path,
    rna_ids: pd.Index,
    rna_shared: np.ndarray,
    rna_private: np.ndarray,
    met_ids: pd.Index,
    met_shared: np.ndarray,
    met_private: np.ndarray,
) -> None:
    lat_dir = output_dir / "latents"
    ensure_dir(lat_dir)
    save_matrix_csv(lat_dir / "z_rna_shared.csv", rna_ids, rna_shared, "RS")
    save_matrix_csv(lat_dir / "z_rna_private.csv", rna_ids, rna_private, "RP")
    save_matrix_csv(lat_dir / "z_met_shared.csv", met_ids, met_shared, "MS")
    save_matrix_csv(lat_dir / "z_met_private.csv", met_ids, met_private, "MP")


# -----------------------------
# 5. Command-line interface
# -----------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--rna", type=Path, required=True)
    p.add_argument("--met", type=Path, required=True)
    p.add_argument("--gencode-bed", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/pc22_n18_r0p5_k10"))
    p.add_argument("--reuse-preprocessed", action="store_true")
    p.add_argument("--cache-source-dir", type=Path, default=None, help="Reuse previously generated MET aggregation and diagnostics to speed up reruns.")

    # feature construction
    p.add_argument("--promoter-window", type=int, default=2000, help="Promoter window around TSS, in base pairs. Typical values: 2000, 5000, 10000.")
    p.add_argument("--met-feature-mode", type=str, default="activity_body_separate",
                   choices=["promoter_activity", "promoter_methylation", "body_methylation", "activity_body_separate", "methylation_body_separate", "activity_body_weighted_sum"])
    p.add_argument("--body-weight", type=float, default=0.75)
    p.add_argument("--body-exclude-promoter", action="store_true", default=True)
    p.add_argument("--include-promoter-in-body", dest="body_exclude_promoter", action="store_false")
    p.add_argument("--min-bin-present-frac", type=float, default=0.05)
    p.add_argument("--min-bin-std", type=float, default=1e-6)
    p.add_argument("--max-gene-nan-frac", type=float, default=0.20)
    p.add_argument("--min-gene-variance", type=float, default=1e-6)
    p.add_argument("--require-body-feature", action="store_true", default=True)

    # gene selection
    p.add_argument("--gene-selection-mode", type=str, default="hvg_corr_lgbm", choices=["hvg", "corr", "hvg_corr", "union_hvg_corr", "lgbm", "hvg_lgbm", "corr_lgbm", "hvg_corr_lgbm", "union_hvg_corr_lgbm"])
    p.add_argument("--n-hvg", type=int, default=2500)
    p.add_argument("--corr-top-n", type=int, default=1500)
    p.add_argument("--corr-min-abs", type=float, default=0.03)
    p.add_argument("--min-selected-genes", type=int, default=800)
    p.add_argument("--max-selected-genes", type=int, default=3000)

    # LightGBM nonlinear gene selection
    p.add_argument("--lgbm-top-n", type=int, default=1500, help="Number of top genes retained by the LightGBM-based gene score.")
    p.add_argument("--lgbm-n-folds", type=int, default=5, help="Number of folds for paired-cell LightGBM cross-fitting.")
    p.add_argument("--lgbm-target-pcs", type=int, default=15, help="Number of target PCs used in cross-modal prediction.")
    p.add_argument("--lgbm-stability-top-n", type=int, default=1500, help="Top genes counted for cross-fold feature stability.")
    p.add_argument("--lgbm-importance-type", type=str, default="gain", choices=["gain", "split"], help="LightGBM feature importance type; gain is recommended.")
    p.add_argument("--lgbm-weight-hvg", type=float, default=0.35)
    p.add_argument("--lgbm-weight-corr", type=float, default=0.25)
    p.add_argument("--lgbm-weight-rna-to-met", type=float, default=0.35)
    p.add_argument("--lgbm-weight-met-to-rna", type=float, default=0.05)
    p.add_argument("--reuse-lgbm-diagnostics", action="store_true", help="Reuse cached LGBM gain/stability diagnostics and recompute the current weighted gene score.")
    p.add_argument("--lgbm-n-estimators", type=int, default=500)
    p.add_argument("--lgbm-learning-rate", type=float, default=0.03)
    p.add_argument("--lgbm-num-leaves", type=int, default=15)
    p.add_argument("--lgbm-max-depth", type=int, default=4)
    p.add_argument("--lgbm-min-child-samples", type=int, default=20)
    p.add_argument("--lgbm-subsample", type=float, default=0.8)
    p.add_argument("--lgbm-colsample-bytree", type=float, default=0.7)
    p.add_argument("--lgbm-reg-alpha", type=float, default=1.0)
    p.add_argument("--lgbm-reg-lambda", type=float, default=5.0)
    p.add_argument("--lgbm-n-jobs", type=int, default=8)

    # Shared/private model
    p.add_argument("--n-pcs", type=int, default=22)
    p.add_argument("--feature-dim", type=int, default=64)
    p.add_argument("--met-chunk-size", type=int, default=20000)
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--epochs", type=int, default=260)
    p.add_argument("--min-epochs", type=int, default=180)
    p.add_argument("--patience", type=int, default=45)
    p.add_argument("--early-stop-delta", type=float, default=1e-4)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--unpaired-batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-patience", type=int, default=20)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--proto-temperature", type=float, default=0.5)
    p.add_argument("--lambda-recon", type=float, default=0.1)
    p.add_argument("--lambda-decouple", type=float, default=0.1)
    p.add_argument("--lambda-private", type=float, default=0.5)
    p.add_argument("--lambda-common", type=float, default=0.5)
    p.add_argument("--private-contrast-weight", type=float, default=0.5)
    p.add_argument("--private-proto-weight", type=float, default=0.5)
    p.add_argument("--common-mse-weight", type=float, default=0.5)
    p.add_argument("--common-mmd-weight", type=float, default=0.5)
    p.add_argument("--pseudo-neighbors", type=int, default=15)
    p.add_argument("--pseudo-resolution", type=float, default=1.0)
    p.add_argument("--paired-fusion-weight", type=float, default=0.5, help="RNA weight in the fused paired-cell unified embedding.")

    # Leiden search
    p.add_argument("--leiden-neighbors", type=int, default=18)
    p.add_argument("--leiden-resolution", type=float, default=0.50)
    p.add_argument("--leiden-metric", type=str, default="cosine")
    p.add_argument("--expected-clusters", type=int, default=10, help="Expected number of Leiden clusters for the original submission; set 0 to skip validation.")
    p.add_argument("--random-state", type=int, default=42)
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    set_seed(args.random_state)
    ensure_dir(args.output_dir)
    save_json({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, args.output_dir / "config.json")

    print(f"========== {EXPERIMENT_NAME} ==========")
    print(f"[Output] {args.output_dir}")

    rna_ids, rna_pcs, met_ids, met_pcs, selected_genes = preprocess_or_load(args)

    labels = make_joint_pseudo_labels(rna_ids, rna_pcs, met_ids, met_pcs, args.output_dir, args.pseudo_neighbors, args.pseudo_resolution)
    rna_model, met_model, history = train_models(rna_ids, rna_pcs, met_ids, met_pcs, labels, args)

    rna_shared, rna_private, rna_emb = encode_model_parts(rna_model, rna_pcs, args.batch_size)
    met_shared, met_private, met_emb = encode_model_parts(met_model, met_pcs, args.batch_size)
    save_latents(args.output_dir, rna_ids, rna_shared, rna_private, met_ids, met_shared, met_private)

    union_ids, unified = build_unified_embeddings(rna_ids, rna_emb, met_ids, met_emb, args.output_dir, args.paired_fusion_weight)
    submission_path, n_clusters = run_fixed_leiden(
        ids=union_ids,
        unified=unified,
        output_dir=args.output_dir,
        n_pcs=args.n_pcs,
        n_neighbors=args.leiden_neighbors,
        resolution=args.leiden_resolution,
        metric=args.leiden_metric,
        random_state=args.random_state,
        expected_clusters=args.expected_clusters,
    )

    summary = {
        "experiment": EXPERIMENT_NAME,
        "output_dir": str(args.output_dir),
        "n_selected_genes": int(len(selected_genes)),
        "rna_pca_shape": list(rna_pcs.shape),
        "met_pca_shape": list(met_pcs.shape),
        "unified_shape": list(unified.shape),
        "training": asdict(history),
        "fixed_leiden": {
            "n_pcs": int(args.n_pcs),
            "n_neighbors": int(args.leiden_neighbors),
            "resolution": float(args.leiden_resolution),
            "n_clusters": int(n_clusters),
            "submission_file": str(submission_path),
        },
    }
    save_json(summary, args.output_dir / "pipeline_summary.json")

    print("\n========== 完成 ==========")
    print(f"输出目录：{args.output_dir}")
    print(f"submission: {submission_path}")
    print(f"submission alias: {args.output_dir / 'submission.csv'}")


if __name__ == "__main__":
    main()

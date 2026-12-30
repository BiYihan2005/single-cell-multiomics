"""Score cell-by-gene CSV matrices after exact, label-based alignment."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def read_matrix(path: str | Path) -> pd.DataFrame:
    """Keep string identifiers exact and reject malformed rows before alignment."""
    cells, rows = [], []
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        genes = next(reader, [])[1:]
        if len(genes) < 2 or not all(g.strip() for g in genes) or len(set(genes)) != len(genes):
            raise ValueError("Expected at least two unique, nonempty gene IDs")
        for line, row in enumerate(reader, start=2):
            if len(row) != len(genes) + 1:
                raise ValueError(f"Unexpected column count on row {line} of {path}")
            cells.append(row[0])
            rows.append(np.asarray(row[1:], dtype=float))
    if len(cells) < 2 or not all(c.strip() for c in cells) or len(set(cells)) != len(cells):
        raise ValueError("Expected at least two unique, nonempty cell IDs")
    values = np.stack(rows)
    if not np.isfinite(values).all():
        raise ValueError("Expression values must be finite")
    return pd.DataFrame(values, index=cells, columns=genes)


def corr(x, y, axis=None):
    """Pearson correlation, undefined when either vector is constant."""
    a = x - x.mean(axis=axis, keepdims=True)
    b = y - y.mean(axis=axis, keepdims=True)
    denom = np.sqrt(np.sum(a * a, axis=axis) * np.sum(b * b, axis=axis))
    # A constant decimal vector can still have a nonzero roundoff residual.
    valid = (np.ptp(x, axis=axis) > 0) & (np.ptp(y, axis=axis) > 0) & (denom > 0)
    return np.divide(np.sum(a * b, axis=axis), denom,
                     out=np.full_like(denom, np.nan), where=valid)


def evaluate(prediction: str | Path, truth: str | Path) -> dict:
    """Score flattened matrices, then summarize correlations along each axis."""
    pred, ref = read_matrix(prediction), read_matrix(truth)
    if set(pred.index) != set(ref.index) or set(pred.columns) != set(ref.columns):
        raise ValueError("Cell and gene ID sets must match exactly")
    x, y = pred.loc[ref.index, ref.columns].to_numpy(), ref.to_numpy()
    result = {
        "pearson": float(corr(x, y)),
        "spearman": float(corr(rankdata(x), rankdata(y))),
        "rmse": np.sqrt(np.mean((x - y) ** 2)),
        "mae": np.mean(np.abs(x - y)),
    }
    for axis, unit in enumerate(("gene", "cell")):
        for name in ("pearson", "spearman"):
            if name == "pearson":
                scores = corr(x, y, axis)
            else:
                scores = corr(rankdata(x, axis=axis), rankdata(y, axis=axis), axis)
            valid = scores[np.isfinite(scores)]
            prefix = f"{unit}_{name}_"
            result[prefix + "valid"] = valid.size
            result[prefix + "total"] = scores.size
            result[prefix + "mean"] = valid.mean() if valid.size else np.nan
            for q in (10, 25, 50, 75, 90):
                result[prefix + f"p{q}"] = np.percentile(valid, q) if valid.size else np.nan
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/metrics.csv"))
    args = parser.parse_args()
    metrics = pd.DataFrame([evaluate(args.prediction, args.truth)])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    metrics.to_csv(args.output, index=False)
    print(metrics.T.to_string(header=False))

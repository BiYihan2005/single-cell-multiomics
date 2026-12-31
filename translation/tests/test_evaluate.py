from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.evaluate import evaluate, read_matrix


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.pred = Path(temp.name) / "pred.csv"
        self.truth = Path(temp.name) / "truth.csv"

    def test_aligned_scores_match_independent_reference_with_ties(self):
        index = ["001", "1", "NA", "Y"]
        genes = ["id", "B", "C"]
        pred = pd.DataFrame([[1, 1, 2], [2, 3, 4], [0, 1, 0], [4, 3, 2]], index, genes)
        truth = pd.DataFrame([[1, 2, 2], [2, 4, 3], [1, 1, 2], [3, 2, 0]], index, genes)
        pred.iloc[::-1, ::-1].to_csv(self.pred, index_label="id")
        truth.to_csv(self.truth, index_label="id")
        scores = evaluate(self.pred, self.truth)
        x, y = pred.to_numpy(), truth.to_numpy()
        self.assertAlmostEqual(scores["mae"], np.abs(x - y).mean())
        self.assertAlmostEqual(scores["rmse"], np.sqrt(((x - y) ** 2).mean()))
        for name, func in (("pearson", pearsonr), ("spearman", spearmanr)):
            self.assertAlmostEqual(scores[name], func(x.ravel(), y.ravel())[0])
            for unit, a, b in (("cell", x, y), ("gene", x.T, y.T)):
                vector = [func(u, v)[0] for u, v in zip(a, b)]
                prefix = f"{unit}_{name}_"
                self.assertEqual(scores[prefix + "valid"], len(vector))
                self.assertAlmostEqual(scores[prefix + "mean"], np.mean(vector))
                for q in (10, 25, 50, 75, 90):
                    self.assertAlmostEqual(scores[prefix + f"p{q}"], np.percentile(vector, q))

    def test_undefined_correlations_are_excluded_and_counted(self):
        self.pred.write_text("id,a,b,c\nx,1,1,1\ny,1,2,3\nz,1,3,2\n")
        self.truth.write_text("id,a,b,c\nx,3,1,2\ny,1,2,3\nz,1,3,2\n")
        scores = evaluate(self.pred, self.truth)
        for unit in ("cell", "gene"):
            for name in ("pearson", "spearman"):
                prefix = f"{unit}_{name}_"
                self.assertEqual(scores[prefix + "valid"], 2)
                self.assertEqual(scores[prefix + "total"], 3)
                self.assertTrue(np.isfinite(scores[prefix + "mean"]))
        self.pred.write_text("id,a,b,c\nx,0.1,0.1,0.1\ny,0.1,0.1,0.1\nz,0.1,0.1,0.1\n")
        scores = evaluate(self.pred, self.truth)
        self.assertEqual(scores["cell_pearson_valid"], 0)
        self.assertTrue(np.isnan(scores["pearson"]))
        self.assertTrue(np.isnan(scores["gene_spearman_p50"]))
        self.assertTrue(np.isfinite(scores["rmse"]))

    def test_mismatched_id_sets_are_never_silently_intersected(self):
        self.truth.write_text("id,a,b\nx,1,2\ny,2,3\n")
        for csv in ("id,a,c\nx,1,2\ny,2,3\n", "id,a,b\nx,1,2\nz,2,3\n"):
            with self.subTest(csv=csv):
                self.pred.write_text(csv)
                with self.assertRaisesRegex(ValueError, "ID sets"):
                    evaluate(self.pred, self.truth)

    def test_malformed_matrices_are_rejected(self):
        for csv in (
            "", "id,a\nx,1\ny,2\n", "id,a,b\nx,1,2\n",
            "id,a,a\nx,1,2\ny,2,3\n", "id,a,b\nx,1,2\nx,2,3\n",
            "id,a,\nx,1,2\ny,2,3\n", "id,a,b\n ,1,2\ny,2,3\n",
            "id,a,b\nx,NaN,2\ny,2,3\n", "id,a,b\nx,inf,2\ny,2,3\n",
            "id,a,b\nx,1\ny,2,3\n", "id,a,b\n0,x,1,2\n1,y,2,3\n",
        ):
            with self.subTest(csv=csv):
                self.pred.write_text(csv)
                with self.assertRaises(ValueError):
                    read_matrix(self.pred)

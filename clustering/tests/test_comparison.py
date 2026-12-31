import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate_clustering import inputs, quality
from src.shared_private_pipeline import compute_bin_gene_weight_map, load_gene_annotation


class ComparisonTests(unittest.TestCase):
    def test_overlap_respects_both_strands(self):
        with tempfile.TemporaryDirectory() as tmp:
            bed = Path(tmp) / "example.bed"
            bed.write_text("a\t100\t200\t+\tA\tx\tx\nb\t100\t200\t-\tB\tx\tx\n")
            genes = load_gene_annotation(bed, {"A", "B"}, 20)
        bins = pd.Index(["a_80_160", "b_140_220", "a_200_220"])
        weights, _, _ = compute_bin_gene_weight_map(bins, genes)
        self.assertEqual(weights, [[(0, 40, 40)], [(1, 40, 40)], []])
        inclusive, _, _ = compute_bin_gene_weight_map(bins, genes, False)
        self.assertEqual(inclusive, [[(0, 40, 60)], [(1, 40, 60)], []])

    def test_pairs_are_aligned_by_id_and_labels_must_cover_all_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("rna_pca", "met_pca", "unified_embeddings"):
                ids = ["03", "01", "02", name]
                if name == "rna_pca":
                    ids.reverse()
                pd.DataFrame({"id": ids, "x": [1, 2, 3, 4]}).to_csv(root / f"{name}.csv", index=False)
            paired, spaces, truth = inputs(root, None)
            self.assertIsNone(truth)
            self.assertEqual(list(paired), ["01", "02", "03"])
            np.testing.assert_array_equal(spaces["Concatenated PCs"], [[3, 2], [2, 3], [4, 1]])
            labels = root / "labels.csv"
            labels.write_text("id,label\n02,z\n01,y\n")
            with self.assertRaisesRegex(ValueError, "one label"):
                inputs(root, labels)
            labels.write_text("id,label\n02,z\n01,y\n03,x\n")
            self.assertEqual(inputs(root, labels)[2].tolist(), ["y", "z", "x"])
            labels.write_text("id,label\n02,z\n02,y\n03,x\n")
            with self.assertRaises(ValueError):
                inputs(root, labels)

    def test_quality_with_permuted_reference_and_without_reference(self):
        x = np.array([[0, 1], [0, 2], [2, 0], [1, 0]], dtype=float)
        y = [0, 0, 1, 1]
        scored = quality(x, y, ["B", "B", "A", "A"])
        for key in ("ari", "nmi", "homogeneity", "completeness"):
            self.assertAlmostEqual(scored[key], 1)
        self.assertNotIn("ari", quality(x, y))
        self.assertTrue(np.isnan(quality(x, [1]*4)["silhouette_cosine"]))

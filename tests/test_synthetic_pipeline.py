from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from scripts.make_synthetic_h5ad import make_synthetic_data
from src.cross_modal_translation_pipeline import build_cell_type_prototypes, preprocess_methylation
from src.evaluate import read_matrix


class SyntheticPipelineTests(unittest.TestCase):
    def test_synthetic_truth_is_separate_reproducible_and_aligned(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            options = dict(n_train=30, n_test=8, n_met_features=7, n_genes=6, seed=17)
            make_synthetic_data(folder, **options)
            test = ad.read_h5ad(folder / "adata_met_test.h5ad")
            train = ad.read_h5ad(folder / "adata_rna_train.h5ad")
            truth = read_matrix(folder / "ground_truth.csv")
            self.assertEqual(test.obs.shape[1], 0)
            self.assertTrue(truth.index.equals(test.obs_names))
            self.assertTrue(truth.columns.equals(train.var_names))
            self.assertTrue(truth.index.intersection(train.obs_names).empty)
            self.assertTrue((truth.to_numpy() >= 0).all())
            make_synthetic_data(folder, **options)
            pd.testing.assert_frame_equal(truth, read_matrix(folder / "ground_truth.csv"))

    def test_train_only_transform_is_independent_of_test_values(self):
        rng = np.random.default_rng(3)
        train = ad.AnnData(rng.normal(size=(20, 4)))
        test = ad.AnnData(rng.normal(size=(8, 4)))
        shifted = ad.AnnData(test.X + 50)
        a, _, _ = preprocess_methylation(train, test, 3, 42, "train_only")
        b, _, _ = preprocess_methylation(train, shifted, 3, 42, "train_only")
        c, _, _ = preprocess_methylation(train, shifted, 3, 42, "transductive")
        np.testing.assert_allclose(a, b)
        self.assertFalse(np.allclose(a, c))

    def test_oof_excludes_held_cells_from_both_classifier_and_means(self):
        rng = np.random.default_rng(97)
        z, test = rng.normal(size=(12, 3)), rng.normal(size=(3, 3))
        labels = np.array(["A", "B"] * 6)
        met = ad.AnnData(z)
        met.obs["MajorType"] = labels
        rna = ad.AnnData(rng.random(size=(12, 4)).astype(np.float32))

        def prototypes(folds):
            return build_cell_type_prototypes(z, test, rna, met, "MajorType", 42, folds)

        _, train, pred, summary = prototypes(3)
        self.assertEqual(summary["prototype_folds"], 3)
        for fit, held in StratifiedKFold(3, shuffle=True, random_state=42).split(z, labels):
            model = LogisticRegression(max_iter=1000, random_state=42).fit(z[fit], labels[fit])
            centers = [rna.X[fit][labels[fit] == label].mean(axis=0) for label in model.classes_]
            expected = model.predict_proba(z[held]) @ np.stack(centers)
            np.testing.assert_allclose(train[held], expected, atol=1e-6)
        _, insample, baseline, _ = prototypes(1)
        np.testing.assert_allclose(pred, baseline)
        self.assertFalse(np.allclose(train, insample))
        with self.assertRaisesRegex(ValueError, "prototype_folds"):
            prototypes(7)

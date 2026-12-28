"""Run after reproduce.py. Check the paper tables and their underlying predictions."""
import unittest

import numpy as np
import pandas as pd

from assessments import expert_scores
from reproduce import verify_data
from run_results import OUT, ROOT, SEED, read_data, tau

REFERENCE = ROOT / "reference"


def read(name, directory=OUT):
    return pd.read_csv(directory / f"{name}.csv", float_precision="round_trip")


class ReplicationTest(unittest.TestCase):
    def test_inputs(self):
        verify_data()
        dev, test = read_data()
        self.assertTrue(dev.index.intersection(test.index).empty)
        inputs = read("inputs").set_index("model").features
        self.assertEqual(len(inputs), 30)
        for key in inputs.filter(regex="^mlp_").index:
            self.assertEqual(inputs[key], inputs["lasso_" + key[4:]])
            self.assertFalse({"id", "score", "split"}.intersection(inputs[key].split(",")))

    def test_selection(self):
        grid = read("mlp_search")
        self.assertEqual(len(grid), 180)
        primary = read("development").query("seed == @SEED").set_index("model")
        self.assertEqual(len(primary), 30)
        for key, group in grid.groupby("model"):
            self.assertEqual(group.widths.nunique(), 12)
            self.assertEqual(group.selected.sum(), 1)
            best = group.loc[group.selected].iloc[0]
            self.assertEqual(best.validation_tau, group.validation_tau.max())
            self.assertEqual(best.widths, primary.loc[key, "widths"])
        choices = read("selection").set_index("family").model
        for family in ("mlp", "lasso"):
            runs = primary.filter(regex="^" + family + "_", axis=0)
            self.assertEqual(choices[family], runs.validation_tau.idxmax())

    def test_development_records(self):
        dev, _ = read_data()
        pred = read("development_predictions").set_index("id")
        self.assertTrue(pred.index.is_unique)
        self.assertEqual(set(pred.index), set(dev.index))
        np.testing.assert_array_equal(pred.score, dev.loc[pred.index, "score"])
        self.assertEqual(pred["sample"].value_counts().to_dict(), {"train": 1600, "validation": 400})
        metrics = read("development")
        self.assertEqual(len(metrics), 90)
        for row in metrics.itertuples():
            for sample, df in pred.groupby("sample"):
                estimates = df[f"{row.model}_{row.seed}"]
                self.assertAlmostEqual(tau(df.score, estimates), getattr(row, sample + "_tau"))
                self.assertAlmostEqual(abs(df.score - estimates).mean(), getattr(row, sample + "_mae"))

    def test_test_records(self):
        dev, test = read_data()
        pred = read("test_predictions").set_index("id")
        self.assertTrue(test.index.equals(pred.index))
        np.testing.assert_array_equal(pred.score, test.score)
        known = {name.split("#")[0] for name in dev.index}
        np.testing.assert_array_equal(pred.act_in_dev, [i.split("#")[0] in known for i in pred.index])
        unseen = pred[~pred.act_in_dev]
        self.assertEqual(len(unseen), 354)
        metrics = read("test").set_index(["sample", "model"])
        for sample, df in [("all", pred), ("unseen", unseen), ("seen", pred[pred.act_in_dev])]:
            for model in read("inputs").model:
                row = metrics.loc[(sample, model)]
                self.assertEqual(row.n, len(df))
                self.assertAlmostEqual(row.tau, tau(df.score, df[model]))
                self.assertAlmostEqual(row.mae, abs(df.score - df[model]).mean())
        tied = pred[pred.degree == 1]
        self.assertEqual(len(tied), 296)
        self.assertEqual(round(tau(tied.score, tied.mlp_count), 3), .464)

    def test_expert_scale(self):
        ratings = pd.DataFrame([[0] * 10, [5] * 10, [5] + [0] * 9])
        np.testing.assert_allclose(expert_scores(ratings), [1, 6, 10 / (9 + 1/6)])
        with self.assertRaises(ValueError):
            expert_scores(ratings + 1)

    def test_reference(self):
        for name in ("bootstrap", "expert_agreement", "centralities", "selection"):
            pd.testing.assert_frame_equal(read(name), read(name, REFERENCE), rtol=0, atol=1e-8)
        for table in (2, 3, 5, 6, 7, 8):
            text = (OUT / f"table{table}.tex").read_text()
            self.assertNotIn("@@", text)
            self.assertEqual(text, (REFERENCE / f"table{table}.tex").read_text())
        for figure in ("salience_correlations", "diagnostics"):
            self.assertTrue((OUT / f"{figure}.pdf").read_bytes().startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main()

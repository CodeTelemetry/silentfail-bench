"""Regression targets at the precision of the paper and its released readouts."""

import unittest

import numpy as np

from fetch import prepare
from metrics import auc, interval, panel, predict
from reproduce import V, attach_scores, run, scored


class Statistics(unittest.TestCase):
    def test_positive_is_failure_and_ties_split_credit(self):
        self.assertEqual(auc([True, False, False], [2, 1, 2]), 0.75)
        with self.assertRaises(ValueError):
            auc([True], [0])

    def test_training_ecdf(self):
        rows = [
            {"split": split, "audit_scores": dict(enumerate(scores))}
            for split, scores in [("train", [1, 2, 3, 4]), ("test", [0, 2, 4, 0])]
        ]
        np.testing.assert_allclose(panel(rows), [0, np.sqrt(1 / 3)])

    def test_held_out_labels_cannot_change_predictions(self):
        x = np.arange(6.0).reshape(-1, 1)
        y = np.array([0, 1, 1, 0, 0, 1], bool)
        test = np.array([False] * 4 + [True] * 2)
        np.testing.assert_allclose(predict(x, y, test), predict(x, y ^ test, test))

    def test_resampling_matches_literal_cluster_draws(self):
        y = np.array([1, 0, 0, 1, 0, 1], bool)
        groups = np.array([0, 0, 0, 1, 1, 2])
        a, b = np.arange(6), np.array([2, 2, 3, 1, 1, 4])
        values = []
        for draw in np.random.default_rng(7).integers(3, size=(100, 3)):
            idx = np.concatenate([np.flatnonzero(groups == g) for g in draw])
            if len(np.unique(y[idx])) == 2:
                values.append(auc(y[idx], b[idx]) - auc(y[idx], a[idx]))
        np.testing.assert_allclose(
            interval(y, groups, [a, b], 7, 100), np.percentile(values, [2.5, 97.5])
        )


class Paper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare(offline=True)
        cls.report = run()

    def test_populations_and_judges(self):
        for tag, n, fail, repos, judge, pair, lines in [
            ("verified", 34, 12, 9, 0.826, 0.415, 0.665),
            ("multilingual", 77, 35, 37, 0.776, 0.409, 0.508),
        ]:
            r = self.report[tag]
            self.assertEqual((r["n"], r["failures"], r["repos"]), (n, fail, repos))
            self.assertEqual(
                [
                    round(x, 3)
                    for x in (
                        r["judges"]["gpt-6-sol"],
                        r["pair_disagreement"],
                        r["lines_added_auc"],
                    )
                ],
                [judge, pair, lines],
            )
        self.assertEqual(self.report["pooled"]["failures"], 47)
        self.assertAlmostEqual(self.report["pooled"]["judges"]["gpt-6-sol"], 0.788, 3)

    def test_verified_endpoint(self):
        t = self.report["verified"]["table5"]
        self.assertAlmostEqual(t["selector"], 0.621, 3)
        self.assertAlmostEqual(t["panel"], 0.508, 3)
        for key, delta, lo, hi in [
            ("loro", -0.076, -0.157, 0.077),
            ("five_fold", -0.189, -0.283, 0.067),
            ("fixed", -0.030, -0.165, 0.245),
        ]:
            self.assertAlmostEqual(t[key]["delta"], delta, 3)
            np.testing.assert_allclose(t[key]["ci"], [lo, hi], atol=0.0005)
        self.assertAlmostEqual(t["within_repo"]["delta"], -0.152, 3)
        self.assertEqual(t["within_repo"]["rows"], 22)

    def test_paired_and_post_hoc(self):
        r = self.report["verified"]
        self.assertEqual(r["paired"]["n"], 31)
        self.assertAlmostEqual(r["paired"]["random_auc"], 0.81, 2)
        self.assertAlmostEqual(r["paired"]["selected_auc"], 0.61, 2)
        for k, v in [
            ("judge_added", 0.14),
            ("panel_added", -0.13),
            ("panel_added_logistic", -0.17),
        ]:
            self.assertAlmostEqual(r["table9"][k]["delta"], v, 2)

    def test_missing_and_mismatched_supplement(self):
        for tag in ("multilingual", "pooled"):
            self.assertIsNone(self.report[tag]["table5"])
            self.assertIsNone(self.report[tag]["table9"])
        path = V / "pilot_free_scored.jsonl"
        rows = scored(path)
        for r in rows:
            del r["u"]
        attach_scores(rows, path)
        self.assertIn("u", rows[0])
        rows[0]["g"] = 1 - rows[0]["g"]
        with self.assertRaises(ValueError):
            attach_scores(rows, path)

    def test_agent_axis(self):
        r = self.report["agent_axis"]
        self.assertEqual((r["empty"], r["graded"], r["failed_tests"]), (20, 436, 71))
        self.assertAlmostEqual(r["mini_failure"], 0.579, 3)
        self.assertAlmostEqual(r["unconditional_failure"], 0.200, 3)
        self.assertEqual(len(r["pool_auc"]), 8)
        self.assertAlmostEqual(r["pool_auc"]["gpt-5"], 0.552, 3)
        self.assertAlmostEqual(max(r["pool_auc"].values()), 0.619, 3)
        self.assertFalse(r["selector_gate"])

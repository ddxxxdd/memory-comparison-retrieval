import sys
import unittest

from scripts import run_stale_v2_linear_vs_gaussian as experiment
import numpy as np


class LinearComparisonTest(unittest.TestCase):
    def test_scores_match_explicit_bank_averages(self):
        rng = np.random.default_rng(20261211)
        vectors = rng.normal(size=(29, 16))
        vectors[1] = vectors[0] + 0.01 * vectors[1]
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        bank, query, probes = vectors[:24], vectors[0], vectors[-4:]
        cosine = bank @ bank.T
        pair_scores = bank @ np.vstack([query, probes]).T
        centered = pair_scores - cosine.mean(axis=1)[:, None] - pair_scores.mean(axis=0) + cosine.mean()
        source = np.log(np.exp(15 * centered[:, 1:]).mean(axis=1)) / 15
        penalty = 4 * np.maximum(0, centered[:, 0] - centered[:, 1:].max(axis=1))
        background = cosine[~np.eye(len(bank), dtype=bool)]
        cutoff = background.mean() + 2 * background.std()
        weights = np.zeros_like(cosine)
        for index, row in enumerate(cosine):
            neighbors = [pos for pos in np.argsort(-row) if pos != index][:5]
            weights[index, neighbors] = np.maximum(0, row[neighbors] - cutoff)
        weights = (weights + weights.T) / 2
        self.assertGreater(weights[0, 1], 0)
        self.assertGreater(penalty.max(), 0)
        expected = np.linalg.solve(np.diag(1 + penalty + 2.5 * weights.sum(axis=1)) - 2.5 * weights, source - source.min())
        np.testing.assert_allclose(experiment.linear_scores(bank, query, probes), expected, rtol=0, atol=1e-12)

    def test_requires_four_probes(self):
        with self.assertRaisesRegex(ValueError, "per-scene"):
            experiment.linear_scores(np.eye(9), np.eye(9)[0], np.eye(9)[:3])

    def test_offline_guard(self):
        with self.assertRaisesRegex(RuntimeError, "Offline"):
            sys.audit("socket.connect", None, None)


if __name__ == "__main__":
    unittest.main()

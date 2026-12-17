import sys
import unittest

import numpy as np

from scripts import run_stale_v2_dev30_mean_state_propagation as experiment


class MeanStatePropagationTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261214)
        vectors = rng.normal(size=(36, 18))
        vectors[1] = vectors[0] + 0.02 * vectors[1]
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        self.bank = vectors[:30]
        self.query = vectors[30]
        self.probes = vectors[31:35]
        self.memory_ids = [f"memory-{index:02d}" for index in range(len(self.bank))]

    def test_rounds_and_exact_solution_follow_the_frozen_equation(self):
        scores, audit = experiment.score_variants(self.bank, self.query, self.probes, self.memory_ids)
        weights, _ = experiment.graph_weights(self.bank, self.memory_ids)
        mean = self.bank.mean(axis=0)
        centered_bank = self.bank - mean
        old_score = centered_bank @ (self.probes.mean(axis=0) - mean)
        new_score = centered_bank @ (self.query - mean)
        initial = old_score - old_score.min()
        penalty = np.maximum(0.0, new_score - old_score)
        degree = weights.sum(axis=1)
        denominator = 1 + experiment.BETA * penalty + experiment.LAMBDA * degree
        one_step = (initial + experiment.LAMBDA * (weights @ initial)) / denominator
        system = np.diag(denominator) - experiment.LAMBDA * weights

        np.testing.assert_allclose(scores["no_graph"], initial / (1 + experiment.BETA * penalty),
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(scores["fixed_1_step"], one_step, rtol=0, atol=1e-12)
        np.testing.assert_allclose(scores["exact_solution"], np.linalg.solve(system, initial),
                                   rtol=0, atol=1e-12)
        self.assertEqual(set(scores), set(experiment.ARMS))
        self.assertGreater(audit["edges"], 0)
        self.assertEqual(set(audit["timing_seconds"]["scoring"]), set(experiment.ARMS))
        self.assertTrue(all(value >= 0 for value in audit["timing_seconds"]["scoring"].values()))

    def test_three_steps_approach_the_exact_solution(self):
        scores, _ = experiment.score_variants(self.bank, self.query, self.probes, self.memory_ids)
        exact_error = np.max(np.abs(scores["fixed_3_step"] - scores["exact_solution"]))
        self.assertLess(exact_error, np.max(np.abs(scores["fixed_1_step"] - scores["exact_solution"])) + 1e-12)
        self.assertTrue(np.isfinite(exact_error))

    def test_offline_guard_rejects_network_events(self):
        with self.assertRaisesRegex(RuntimeError, "Offline evaluation blocked"):
            sys.audit("socket.connect", None, None)


if __name__ == "__main__":
    unittest.main()

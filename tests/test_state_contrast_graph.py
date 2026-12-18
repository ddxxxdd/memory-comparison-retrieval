import numpy as np

from memory_retrieval.baselines import rank
from memory_retrieval.bipolar_graph import (STATE_CONTRAST_BETA, STATE_CONTRAST_EDGE_SIGMA,
    STATE_CONTRAST_K, STATE_CONTRAST_LAMBDA, build_state_contrast_graph,
    compute_state_contrast_scores)
from memory_retrieval.data import Memory


def documents(count):
    return [Memory(f"memory-{index:02d}", "text", "test") for index in range(count)]


def test_graph_matches_directed_thresholded_topk():
    generator = np.random.default_rng(20261214)
    bank = generator.normal(size=(36, 24))
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    # Build a dense 6-node cluster (0..5) and one satellite (6) so node 6 ranks
    # node 0 first while node 0's Top-5 is filled by nodes 1..5 (one-way edge 6 -> 0).
    axis = bank[6] - (bank[6] @ bank[0]) * bank[0]
    axis /= np.linalg.norm(axis)
    for index in range(1, 6):
        bank[index] = bank[0] - 0.02 * axis + 0.005 * bank[index]
        bank[index] /= np.linalg.norm(bank[index])
    bank[6] = bank[0] + 0.15 * axis
    bank[6] /= np.linalg.norm(bank[6])
    docs = documents(len(bank))
    original = bank.copy()

    actual = build_state_contrast_graph(bank, docs)

    similarities = bank @ bank.T
    off_diagonal = similarities[~np.eye(len(bank), dtype=bool)]
    threshold = off_diagonal.mean() + STATE_CONTRAST_EDGE_SIGMA * off_diagonal.std()
    expected = np.zeros_like(similarities)
    for index, row in enumerate(similarities):
        neighbors = [candidate for candidate in rank(row, docs) if candidate != index][:STATE_CONTRAST_K]
        expected[index, neighbors] = np.maximum(0.0, row[neighbors] - threshold)
    np.fill_diagonal(expected, 0.0)

    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(bank, original)
    assert np.all(actual >= 0)
    assert np.all(np.diag(actual) == 0)
    assert actual[6, 0] > 0 and actual[0, 6] == 0
    assert not np.array_equal(actual, actual.T)


def test_scores_are_the_exact_all_candidate_linear_solution():
    generator = np.random.default_rng(20261215)
    values = generator.normal(size=(42, 24))
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    bank = values[:36]
    bank[1] = bank[0] + 0.01 * bank[1]
    bank[1] /= np.linalg.norm(bank[1])
    query = values[36]
    probes = values[37:41]
    weights = build_state_contrast_graph(bank, documents(len(bank)))

    actual = compute_state_contrast_scores(query, probes, bank, weights)

    bank_mean = bank.mean(axis=0)
    centered_bank = bank - bank_mean
    probe_mean = probes.mean(axis=0)
    old_state_score = centered_bank @ (probe_mean - bank_mean)
    new_state_score = centered_bank @ (query - bank_mean)
    initial = old_state_score - old_state_score.min()
    penalty = np.maximum(0.0, new_state_score - old_state_score)
    degree = weights.sum(axis=1)
    laplacian = np.diag(degree) - weights
    system = (np.eye(len(bank)) + STATE_CONTRAST_LAMBDA * laplacian
              + STATE_CONTRAST_BETA * np.diag(penalty))
    expected = np.linalg.solve(system, initial)

    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    assert actual.shape == (len(bank),)
    assert np.isfinite(actual).all()


def test_singleton_library_returns_a_finite_score():
    bank = np.array([[1.0, 0.0]])
    query = np.array([0.0, 1.0])
    probes = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])
    weights = build_state_contrast_graph(bank, documents(1))

    actual = compute_state_contrast_scores(query, probes, bank, weights)

    np.testing.assert_array_equal(weights, np.zeros((1, 1)))
    np.testing.assert_array_equal(actual, [0.0])

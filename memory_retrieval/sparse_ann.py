"""Sparse directed positive diffusion over exact or HNSW neighbors."""

from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

import numpy as np


GRAPH_K, CACHED_K, TOP_SEEDS, ALPHA = 5, 20, 5, 0.2
PROBE_K, UPDATE_K = 100, 50
HNSW_M, EF_CONSTRUCTION, GRAPH_EF, SEARCH_EF = 16, 100, 64, 128
FAISS_THREADS, EXACT_BLOCK = 4, 128


def best(positions, values, ids, count):
    if count < 1:
        raise ValueError("Ranking depth must be positive")
    if len(positions) > count:
        threshold = np.partition(values, len(values) - count)[-count]
        keep = values >= threshold
        positions, values = positions[keep], values[keep]
    order = np.lexsort((ids[positions], -values))[:count]
    return positions[order], values[order]


def probe_scores(bank, probes, *, centroid=None):
    initial = np.maximum.reduce([bank @ probe for probe in probes])
    if centroid is None:
        return initial
    centrality = np.einsum("ij,j->i", bank, centroid, dtype=np.float64)
    return (initial - (centrality - centroid @ centroid)).astype(initial.dtype)


@dataclass
class Retrieval:
    positions: np.ndarray
    scores: np.ndarray
    seeds: np.ndarray
    initial_candidates: int
    expanded_candidates: int


class SparseGraph:
    def __init__(self, bank, ids, *, approximate, reserve=0, snapshot=None):
        if (bank.ndim != 2 or bank.dtype != np.float32 or not len(bank) or len(bank) != len(ids)
                or len(set(ids)) != len(ids) or not np.isfinite(bank).all()
                or not np.allclose(np.einsum("ij,ij->i", bank, bank), 1, rtol=0, atol=2e-6)):
            raise ValueError("Expected finite FP32 unit vectors and unique memory IDs")
        self.approximate = approximate
        self.size = self.active_count = len(bank)
        self._vector_sum = bank.sum(axis=0, dtype=np.float64)
        capacity = len(bank) + reserve
        self.bank = np.empty((capacity, bank.shape[1]), dtype=np.float32)
        self.bank[:self.size] = bank
        self.exact_bank = None
        if not approximate:
            self.exact_bank = np.empty(self.bank.shape, dtype=np.float64)
            self.exact_bank[:self.size] = bank
        self.ids = np.empty(capacity, dtype=object)
        self.ids[:self.size] = ids
        self.slots = {memory_id: slot for slot, memory_id in enumerate(ids)}
        self.alive = np.zeros(capacity, dtype=bool)
        self.alive[:self.size] = True
        self.neighbors = np.full((capacity, CACHED_K), -1, dtype=np.int32)
        self.similarities = np.zeros((capacity, CACHED_K), dtype=np.float32)
        self.incoming = [{} for _ in range(capacity)]
        self.cached_by = None if approximate else [set() for _ in range(capacity)]
        self.deleted = []
        self.vacant_slots = {}
        self.index = None
        self.index_seconds = 0.0
        if snapshot is not None:
            self._restore(*snapshot)
            return
        if approximate:
            import faiss

            faiss.omp_set_num_threads(FAISS_THREADS)
            started = perf_counter()
            self.index = faiss.IndexHNSWFlat(bank.shape[1], HNSW_M, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = EF_CONSTRUCTION
            self.index.add(self.bank[:self.size])
            self.index_seconds = perf_counter() - started
        self._build_rows(np.arange(self.size, dtype=np.int32))

    def _restore(self, neighbors, similarities, index):
        shape = (self.size, CACHED_K)
        if (neighbors.shape != shape or neighbors.dtype != np.int32 or similarities.shape != shape
                or similarities.dtype != np.float32 or (index is not None) != self.approximate):
            raise ValueError("Saved graph shape or index type differs")
        if index is not None:
            import faiss

            faiss.omp_set_num_threads(FAISS_THREADS)
            if (not isinstance(index, faiss.IndexHNSWFlat) or index.d != self.bank.shape[1]
                    or index.ntotal != self.size or index.metric_type != faiss.METRIC_INNER_PRODUCT
                    or index.hnsw.efConstruction != EF_CONSTRUCTION):
                raise ValueError("Saved HNSW index differs from the frozen graph configuration")
        self.index = index
        for row, (positions, scores) in enumerate(zip(neighbors, similarities, strict=True)):
            count = np.count_nonzero(positions != -1)
            live, values = positions[:count], scores[:count]
            if (np.any(live < 0) or np.any(live >= self.size) or len(set(live)) != count or row in live
                    or not np.isfinite(values).all() or np.any(values <= 0)
                    or np.any(positions[count:] != -1) or np.any(scores[count:] != 0)):
                raise ValueError(f"Invalid saved graph row: {row}")
            ordered, _ = best(live, values, self.ids, CACHED_K)
            if not np.array_equal(ordered, live):
                raise ValueError(f"Saved graph row is out of order: {row}")
            self._replace(row, live, values)

    def _grow(self):
        extra = max(len(self.bank) // 2, 1)
        self.bank = np.concatenate((self.bank, np.empty((extra, self.bank.shape[1]), dtype=np.float32)))
        if self.exact_bank is not None:
            self.exact_bank = np.concatenate((self.exact_bank, np.empty((extra, self.bank.shape[1]), dtype=np.float64)))
        self.ids = np.concatenate((self.ids, np.empty(extra, dtype=object)))
        self.alive = np.pad(self.alive, (0, extra))
        self.neighbors = np.pad(self.neighbors, ((0, extra), (0, 0)), constant_values=-1)
        self.similarities = np.pad(self.similarities, ((0, extra), (0, 0)))
        self.incoming.extend({} for _ in range(extra))
        if self.cached_by is not None:
            self.cached_by.extend(set() for _ in range(extra))

    def _weights(self, values):
        return values / values.sum(dtype=np.float32) if len(values) else values

    def _cache(self, row, excluded=-1):
        neighbors = self.neighbors[row]
        keep = (neighbors >= 0) & (neighbors != excluded) & self.alive[neighbors]
        return neighbors[keep], self.similarities[row, keep]

    def _replace(self, row, neighbors, values):
        if self.cached_by is not None:
            for previous in self.neighbors[row]:
                if previous >= 0:
                    self.cached_by[previous].discard(row)
            for neighbor in neighbors:
                self.cached_by[neighbor].add(int(row))
        for previous in self.neighbors[row, :GRAPH_K]:
            if previous >= 0:
                self.incoming[previous].pop(row, None)
        self.neighbors[row].fill(-1)
        self.similarities[row].fill(0)
        self.neighbors[row, :len(neighbors)] = neighbors
        self.similarities[row, :len(values)] = values
        for neighbor, weight in zip(neighbors[:GRAPH_K], self._weights(values[:GRAPH_K]), strict=True):
            self.incoming[neighbor][int(row)] = weight

    def _search(self, vectors, count, ef, excluded=None, forbidden=-1):
        import faiss

        allowed = self.active_count - int(forbidden >= 0)
        depth = min(allowed, count + int(excluded is not None))
        if not depth:
            for _ in vectors:
                yield np.empty(0, dtype=np.int32)
            return
        parameters = faiss.SearchParametersHNSW()
        parameters.efSearch = max(ef, depth)
        if self.deleted or forbidden >= 0:
            blocked = self.deleted + ([forbidden] if forbidden >= 0 else [])
            blocked_ids = faiss.IDSelectorBatch(np.asarray(blocked, dtype=np.int64))
            allowed_ids = faiss.IDSelectorNot(blocked_ids)
            parameters.sel = allowed_ids
        _, matches = self.index.search(np.ascontiguousarray(vectors), depth, params=parameters)
        for offset, positions in enumerate(matches):
            keep = (positions >= 0) & self.alive[positions]
            if excluded is not None:
                keep &= positions != excluded[offset]
            yield positions[keep][:count].astype(np.int32, copy=False)

    def _similar_neighbors(self, row, candidates):
        values = (self.bank[candidates].astype(np.float64) @ self.bank[row]).astype(np.float32)
        mask = values > 0
        return best(candidates[mask], values[mask], self.ids, CACHED_K)

    def _build_rows(self, rows):
        if self.approximate:
            for start in range(0, len(rows), EXACT_BLOCK):
                block = rows[start:start + EXACT_BLOCK]
                suggestions = self._search(self.bank[block], CACHED_K, GRAPH_EF, block)
                for row, candidates in zip(block, suggestions, strict=True):
                    self._replace(row, *self._similar_neighbors(row, candidates))
            return
        for start in range(0, len(rows), EXACT_BLOCK):
            block = rows[start:start + EXACT_BLOCK]
            scores = (self.exact_bank[block] @ self.exact_bank[:self.size].T).astype(np.float32)
            scores[:, ~self.alive[:self.size]] = -np.inf
            scores[np.arange(len(block)), block] = -np.inf
            width = min(CACHED_K, self.size)
            thresholds = np.partition(scores, self.size - width, axis=1)[:, -width]
            for row, values, threshold in zip(block, scores, thresholds, strict=True):
                candidates = np.flatnonzero((values > 0) & (values >= threshold)).astype(np.int32)
                self._replace(row, *best(candidates, values[candidates], self.ids, CACHED_K))

    def retrieve(self, probes, *, approximate_probes=False, calibrate_centrality=False, exclude_id=None, count=10):
        if probes.shape != (4, self.bank.shape[1]) or probes.dtype != np.float32 or not np.isfinite(probes).all():
            raise ValueError("Expected four finite FP32 probes in corpus dimensions")
        if approximate_probes and self.index is None:
            raise ValueError("Approximate probes require an HNSW index")
        excluded = self.slots[exclude_id] if exclude_id is not None else -1
        centroid = None
        eligible_count = self.active_count - int(excluded >= 0)
        if calibrate_centrality and eligible_count:
            total = self._vector_sum if excluded < 0 else self._vector_sum - self.bank[excluded]
            centroid = total / eligible_count
        if approximate_probes:
            search_probes = probes if centroid is None else (probes - centroid).astype(probes.dtype)
            pool = np.unique(np.concatenate(list(self._search(search_probes, PROBE_K, SEARCH_EF, forbidden=excluded))))
            initial = probe_scores(self.bank[pool], probes, centroid=centroid)
        else:
            pool = np.flatnonzero(self.alive[:self.size]).astype(np.int32)
            if excluded >= 0:
                pool = pool[pool != excluded]
            initial = probe_scores(self.bank[:self.size], probes, centroid=centroid)[pool]
        seeds, strengths = best(pool, initial, self.ids, TOP_SEEDS)
        removed = self.incoming[excluded] if excluded >= 0 else {}
        bonus = defaultdict(np.float32)
        strength = {seed: value for seed, value in zip(seeds, strengths, strict=True)
                    if not calibrate_centrality or value > 0}
        for seed, value in strength.items():
            for row, weight in self.incoming[seed].items():
                if row != excluded and row not in removed:
                    bonus[row] += weight * value
        for row in removed:
            neighbors, values = self._cache(row, excluded)
            if self.approximate and len(neighbors) < min(GRAPH_K, self.active_count - 2):
                candidates, = self._search(self.bank[row:row + 1], CACHED_K, GRAPH_EF, [row], excluded)
                neighbors, values = self._similar_neighbors(row, candidates)
            for neighbor, weight in zip(neighbors[:GRAPH_K], self._weights(values[:GRAPH_K]), strict=True):
                if neighbor in strength:
                    bonus[row] += weight * strength[neighbor]
        additions = np.empty(0, dtype=np.int32)
        if approximate_probes and bonus:
            additions = np.setdiff1d(np.fromiter(bonus, dtype=np.int32), pool, assume_unique=True)
            if len(additions):
                additional_scores = probe_scores(self.bank[additions], probes, centroid=centroid)
                initial = np.concatenate((initial, additional_scores))
        candidates = np.concatenate((pool, additions)) if len(additions) else pool
        scores = (1 - ALPHA) * initial
        if bonus:
            rows = np.fromiter(bonus, dtype=np.int32)
            offsets = np.argsort(candidates) if len(additions) else None
            if offsets is None:
                offsets = np.searchsorted(candidates, rows)
            else:
                offsets = offsets[np.searchsorted(candidates[offsets], rows)]
            scores[offsets] += ALPHA * np.fromiter(bonus.values(), dtype=np.float32)
        positions, result = best(candidates, scores, self.ids, count)
        return Retrieval(positions, result, seeds, len(pool), len(additions))

    def delete(self, memory_id):
        row = self.slots.pop(memory_id)
        affected = np.fromiter(self.incoming[row] if self.approximate else self.cached_by[row], dtype=np.int32)
        self.alive[row] = False
        self.active_count -= 1
        if self.active_count:
            self._vector_sum -= self.bank[row]
        else:
            self._vector_sum.fill(0.0)
        if self.approximate:
            self.deleted.append(row)
        else:
            self.vacant_slots[memory_id] = row
        self._replace(row, [], np.empty(0, dtype=np.float32))
        if not self.approximate:
            self._build_rows(affected)
            return len(affected)
        refill = []
        for receiver in affected:
            positions, values = self._cache(receiver)
            if len(positions) < min(GRAPH_K, self.active_count - 1):
                refill.append(receiver)
            else:
                self._replace(receiver, positions, values)
        self._build_rows(np.asarray(refill, dtype=np.int32))
        return len(affected)

    def _eligible(self, rows, values, memory_id, width):
        tail = self.neighbors[rows, width - 1]
        scores = self.similarities[rows, width - 1]
        vacant = (tail < 0) | ~self.alive[self.neighbors[rows, :width]].all(axis=1)
        eligible = (values > 0) & (vacant | (values > scores))
        ties = np.flatnonzero((values > 0) & ~vacant & (values == scores))
        eligible[ties] = memory_id < self.ids[tail[ties]]
        return rows[eligible], values[eligible]

    def insert(self, memory_id, vector):
        if memory_id in self.slots or vector.shape != (self.bank.shape[1],) or vector.dtype != np.float32:
            raise ValueError("Insert requires a new live ID and one FP32 vector in corpus dimensions")
        if not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1, atol=1e-6, rtol=0):
            raise ValueError("Insert requires a finite unit vector")
        row = self.vacant_slots.pop(memory_id, self.size) if not self.approximate else self.size
        if row == len(self.bank):
            self._grow()
        self.bank[row], self.ids[row] = vector, memory_id
        if self.approximate:
            pool, = self._search(vector[None], UPDATE_K, SEARCH_EF)
            values = (self.bank[pool].astype(np.float64) @ vector).astype(np.float32)
        else:
            self.exact_bank[row] = vector
            pool = np.flatnonzero(self.alive[:self.size]).astype(np.int32)
            values = (self.exact_bank[:self.size] @ self.exact_bank[row])[pool].astype(np.float32)
        affected, strengths = self._eligible(pool, values, memory_id, CACHED_K)
        self.slots[memory_id] = row
        self.alive[row] = True
        self.size = max(self.size, row + 1)
        self.active_count += 1
        self._vector_sum += vector
        if self.approximate:
            self.index.add(vector[None])
        positive = values > 0
        self._replace(row, *best(pool[positive], values[positive], self.ids, CACHED_K))
        for receiver, strength in zip(affected, strengths, strict=True):
            positions, previous = self._cache(receiver)
            self._replace(receiver, *best(np.append(positions, np.int32(row)),
                                          np.append(previous, strength), self.ids, CACHED_K))
        return len(affected)

    def top_edges(self, row):
        positions, _ = self._cache(row)
        return {self.ids[neighbor] for neighbor in positions[:GRAPH_K]}

    def missed_insertions(self, memory_id):
        slot = self.slots[memory_id]
        rows = np.flatnonzero(self.alive[:self.size]).astype(np.int32)
        rows = rows[rows != slot]
        top = self.neighbors[rows, :GRAPH_K]
        unlinked = ~((top == slot).any(axis=1))
        rows = rows[unlinked]
        if self.approximate:
            values = (self.bank[rows].astype(np.float64) @ self.bank[slot]).astype(np.float32)
        else:
            values = (self.exact_bank[:self.size] @ self.exact_bank[slot])[rows].astype(np.float32)
        missed, _ = self._eligible(rows, values, memory_id, GRAPH_K)
        return len(missed)

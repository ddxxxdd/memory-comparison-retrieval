"""Load the immutable package snapshot used by the historical STALE V2 runs."""

from dataclasses import dataclass
import importlib
import importlib.util
from pathlib import Path
import sys

from memory_retrieval.data import sha256_file


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_ROOT = ROOT / "historical_v2_20261125" / "memory_retrieval"
SNAPSHOT_PACKAGE = "_stale_v2_historical_20261125"


@dataclass(frozen=True)
class HistoricalImplementation:
    """A verified implementation selected by an experiment protocol."""

    source: str
    package_root: Path
    package_hashes: dict
    graph: object | None = None
    experiment: object | None = None
    modules: dict | None = None

    def verify(self):
        actual = {name: sha256_file(self.package_root / name) for name in self.package_hashes}
        if actual != self.package_hashes:
            raise ValueError(f"Historical implementation changed: {self.package_root}")


def _hashes(root, names):
    if not all((root / name).is_file() for name in names):
        return None
    return {name: sha256_file(root / name) for name in names}


def _load_snapshot_modules():
    existing = sys.modules.get(SNAPSHOT_PACKAGE)
    if existing is None:
        spec = importlib.util.spec_from_file_location(
            SNAPSHOT_PACKAGE,
            SNAPSHOT_ROOT / "__init__.py",
            submodule_search_locations=[str(SNAPSHOT_ROOT)],
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load historical package: {SNAPSHOT_ROOT}")
        existing = importlib.util.module_from_spec(spec)
        sys.modules[SNAPSHOT_PACKAGE] = existing
        spec.loader.exec_module(existing)
    names = ("api", "baselines", "config", "data", "dataset", "encoders",
             "evaluation", "ocsp", "sparsecl", "bipolar_graph", "experiment")
    modules = {name: importlib.import_module(f"{SNAPSHOT_PACKAGE}.{name}") for name in names}
    return modules["bipolar_graph"], modules["experiment"], modules


def select_implementation(expected_hashes, current_root):
    """Select an exact snapshot or an exact current package for synthetic tests.

    Historical protocols use the snapshot. A protocol generated from the current
    package may continue to use the current package only when every recorded hash
    matches it exactly.
    """
    expected_hashes = dict(expected_hashes)
    snapshot_actual = _hashes(SNAPSHOT_ROOT, expected_hashes)
    if snapshot_actual == expected_hashes:
        graph, experiment, modules = _load_snapshot_modules()
        return HistoricalImplementation("snapshot", SNAPSHOT_ROOT, expected_hashes, graph, experiment, modules)

    current_actual = _hashes(Path(current_root), expected_hashes)
    if current_actual == expected_hashes:
        return HistoricalImplementation("current", Path(current_root), expected_hashes)

    raise ValueError(
        "No exact implementation matches the historical protocol: "
        f"snapshot={SNAPSHOT_ROOT}, current={current_root}"
    )

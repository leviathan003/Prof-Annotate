"""scripts/bench_index.py (plan 1.5).

The smoke test runs every measurement on a tiny dataset in the normal suite,
so the script cannot rot between benchmark runs. The `bench` tests run it at
real sizes and assert the targets reached so far; run them with
`pytest -m bench`.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "bench_index.py"


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("bench_index", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _empty_labels(root: Path) -> list[Path]:
    return [p for p in (root / "labels").rglob("*.txt") if p.stat().st_size == 0]


@pytest.mark.gui
def test_bench_smoke(bench, qapp, tmp_path) -> None:
    root = tmp_path / "syn"
    meta = bench.generate_dataset(root, 40, seed=3)
    assert bench.generate_dataset(root, 40, seed=3) == meta, "reused, not regenerated"
    assert len(list((root / "images").rglob("*.jpg"))) == 40
    labelled = bench.count_label_files(root)
    assert 0 < labelled < 40

    ix = bench.bench_index(root, repeat=1)
    assert ix["images"] == 40 and ix["load_dataset_ms"] >= 0

    gui = bench.bench_gui(root, 40, steps=3, prefetch_steps=2, misses=1)
    assert gui["open"]["indexed"] == 40
    assert gui["unexpected_dialogs"] == []
    assert set(gui["nav"]) == {"train_start", "train_mid", "train_end", "val_end"}
    assert gui["nav"]["train_mid"]["next"]["n"] == 3
    pf = gui["prefetch"]
    assert pf["display_hit"].get("n", 0) + pf["display_step_miss"].get("n", 0) == 2
    assert _empty_labels(root) == [], "labels created by the open are cleaned up"
    assert bench.count_label_files(root) == labelled


@pytest.mark.bench
@pytest.mark.gui
@pytest.mark.timeout(600)
@pytest.mark.parametrize("n", [10_000, 100_000])
def test_nav_bookkeeping_is_constant(bench, qapp, tmp_path_factory, n) -> None:
    """Plan 2.2 target: nav-step bookkeeping < 5 ms, wherever the image sits."""
    root = tmp_path_factory.mktemp("bench") / f"syn_{n}"
    bench.generate_dataset(root, n)
    gui = bench.bench_gui(root, n, steps=30, prefetch_steps=5, misses=2)
    for pos, r in gui["nav"].items():
        for action in ("next", "prev", "select"):
            assert r[action]["median_ms"] < 5, f"{pos} {action}: {r[action]}"

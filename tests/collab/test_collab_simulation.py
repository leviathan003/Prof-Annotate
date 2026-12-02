"""Random multi-annotator sessions on a shared dataset converge
(tools/simulate_collab.py; invariants in its docstring)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.git

TOOL = Path(__file__).resolve().parents[2] / "tools" / "simulate_collab.py"


@pytest.fixture(scope="module")
def sim():
    spec = importlib.util.spec_from_file_location("simulate_collab", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # its dataclasses look their module up there
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_three_annotators_converge(sim, seed, tmp_path) -> None:
    stats = sim.simulate(annotators=3, rounds=40, seed=seed, workdir=tmp_path)
    assert stats.syncs > 0 and stats.edits > 0 and stats.marks > 0


@pytest.mark.slow
@pytest.mark.timeout(900)  # ~15 s on Linux; thousands of git processes take minutes on Windows
def test_four_annotators_soak_with_races(sim, tmp_path) -> None:
    stats = sim.simulate(annotators=4, rounds=200, seed=34, workdir=tmp_path)
    assert stats.conflicts > 0 and stats.rejected_pushes > 0  # both paths were exercised

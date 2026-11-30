import importlib.util
from pathlib import Path

import numpy as np
import pytest

from radiation_edge_ai.hardware.deployment_catalogue import catalogue


def load_screen():
    path = Path(__file__).resolve().parents[1] / "scripts" / "screen_deepblink_foci.py"
    spec = importlib.util.spec_from_file_location("deepblink_screen", path)
    screen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(screen)
    return screen


def test_deepblink_matching_preserves_distinct_spots_and_inclusive_radius():
    pytest.importorskip("scipy")
    screen = load_screen()
    reference = np.array([[0, 0], [0, 5]])
    predicted = np.array([[0, 1], [0, -5]])
    assert screen.matched(reference, predicted) == 2
    assert screen.matched(reference, predicted[:1]) == 1
    assert screen.matched(reference, [[6, 0]]) == 0
    assert screen.matched(reference, []) == 0


def test_deepblink_catalogue_keeps_transfer_screen_experimental():
    row = catalogue()["deepblink-smfish1"]
    assert row["track"] == "experimental"
    assert row["artifacts"]["checkpoint"][1] == load_screen().WEIGHT
    assert row["engineering"]["physical_kl720"] == "not_run"

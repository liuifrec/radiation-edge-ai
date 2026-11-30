import copy
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from radiation_edge_ai import ground_mission as mission


MANIFEST = Path(__file__).resolve().parents[1] / "docs/public_demos/ground_mission_v1.json"


def test_frozen_acquisition_schedule_and_integrity():
    plan = json.loads(MANIFEST.read_bytes())
    mission.validate(plan)
    assert len(plan["acquisitions"]) == 12 and sum(v["delivered"] for v in plan["acquisitions"]) == 11
    for mutate in (
        lambda p: p["models"].update(r1="other"),
        lambda p: p["acquisitions"][0].update(dose_gy=float("nan")),
        lambda p: p["acquisitions"][1].update(id=p["acquisitions"][0]["id"]),
        lambda p: p["acquisitions"][0]["inputs"]["fitc"].update(filename="../escape.tif"),
    ):
        modified = copy.deepcopy(plan)
        mutate(modified)
        with pytest.raises(ValueError):
            mission.validate(modified)
    with pytest.raises(RuntimeError, match="Network"):
        mission.offline_guard("socket.connect", ())
    mission.offline_guard("open", ())


def test_packet_preserves_missed_delivery_and_enforces_budget(tmp_path):
    plan = json.loads(MANIFEST.read_bytes())
    (tmp_path/"schedule.json").write_bytes(MANIFEST.read_bytes())
    row = {"id": "missing", "simulated_arrival_min": 0, "status": "missed", "reason": "simulated"}
    assert mission._summaries([row], plan, tmp_path) == 0
    packet = tmp_path / "transmission.zip"
    sealed = packet.read_bytes()
    with ZipFile(packet) as archive:
        assert set(archive.namelist()) == {"qc.csv", "scope.json"}
        assert "missing,0,missed,simulated" in archive.read("qc.csv").decode()
    plan["downlink_budget_bytes"] = 1
    with pytest.raises(ValueError, match="budget"):
        mission._summaries([row], plan, tmp_path)
    assert packet.read_bytes() == sealed


def test_rejected_image_persists_qc_without_loading_a_model(tmp_path):
    from types import SimpleNamespace

    plan = json.loads(MANIFEST.read_bytes())
    folder = tmp_path / "local"
    folder.mkdir()
    proc = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=1024))
    event = mission._event(plan["acquisitions"][0], tmp_path/"absent", tmp_path, folder, None, proc)
    assert event["status"] == "rejected" and event["reason"]
    assert "models" not in event and not event["files"]

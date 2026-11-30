import json
from pathlib import Path

import numpy as np
import pytest

from radiation_edge_ai.comet_demo import PANELS, digest, select_fields
from radiation_edge_ai.comet_heads import POLICY_SHA, array_sha, compare, semantics


def test_frozen_membership_roles_and_protocol_identity():
    path = Path(__file__).resolve().parents[1] / "docs/COMPASS_RAW_HEADS_V2.json"
    policy = json.loads(path.read_text("utf-8"))
    assert digest(path.read_bytes().replace(b"\r\n", b"\n")) == POLICY_SHA
    names = [
        f"{split}/{stratum}{i}.jpg"
        for split in ("TRAIN_DATA", "TEST_DATA")
        for stratum in ("normal", "hard")
        for i in range(15)
    ]
    strata = {Path(x).stem: "".join(c for c in Path(x).stem if not c.isdigit()) for x in names}
    original = {p for _, p in select_fields(names, strata)}
    cohorts = {}
    for role, key in [("engineering", "engineering-v2"), ("public_test", "public-test-v2")]:
        split, count, skip, _ = PANELS[key]
        assert policy[role] == {"partition": split, "per_stratum": count, "skip_per_stratum": skip}
        cohorts[key] = {p for _, p in select_fields(names, strata, count, split=split, skip=skip)}
        assert len(cohorts[key]) == count * 2
        assert not (cohorts[key] & original)
    assert not (cohorts["engineering-v2"] & cohorts["public-test-v2"])


def test_host_gate_preserves_order_and_counts_binary_pixel_changes():
    classes = np.array([1, 2])
    masks = np.array([[1, 7], [3, 9]], dtype=np.uint8)
    assert semantics(classes, masks, classes, masks.copy())["passed"]
    changed = masks.copy()
    changed[1, 1] ^= 3
    score = semantics(classes, masks, classes, changed)
    assert not score["passed"] and score["mask_pixels_changed"] == 2
    score = semantics(classes, masks, classes[::-1], masks)
    assert not score["passed"] and score["mask_pixels_changed"] is None


def test_raw_head_gate_uses_the_decoded_graph_tolerance():
    policy = {"numerical_gate": {"absolute": 1e-4, "relative": 1e-4}}
    ref = np.array([0.0, 1.0], dtype=np.float32)
    candidate = ref.copy()
    candidate[0] = 0.00015
    assert compare([ref], [candidate], ["logits"], policy)[0]["outside"] == 1
    assert array_sha(ref) != array_sha(candidate)
    with pytest.raises(ValueError, match="Unexpected neural output shape"):
        compare([ref], [candidate.reshape(2, 1)], ["logits"], policy)

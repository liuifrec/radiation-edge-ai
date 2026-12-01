"""Offline checks of the v3 packet ABI used by the acquisition verifier."""
import runpy
import struct
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def verifier():
    path = Path(__file__).parents[1] / "scripts/analysis/check_dnai_research_kl720.py"
    return runpy.run_path(str(path))


def packet():
    raw = bytearray(2592 + 3 * 512 * 512)
    struct.pack_into("<2I", raw, 0, 301933226, len(raw))
    struct.pack_into("<4I", raw, 328, 0x720, 3, 0, 1)
    struct.pack_into("<2I", raw, 344, 3 * 512 * 512, 1)
    struct.pack_into("<14I", raw, 352, 0, 786432, 0, 0, 5, 0, 0, 0, 512, 512, 3, 0, 0, 1065533276)
    raw[2592:2596] = bytes([128, 255, 0, 127])
    return raw


def test_signed_v3_packet_and_lane_order(verifier):
    decoded = verifier["decode"](packet(), 3)
    assert decoded.shape == (1, 3, 512, 512) and decoded.dtype == np.float32
    expected = np.array([-128, -1, 0, 127], dtype=np.float32) / np.float32(1.0214648246765137)
    np.testing.assert_array_equal(decoded.ravel()[:4].view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("offset", [4, 332, 352 + 4 * 4, 352 + 13 * 4])
def test_packet_rejects_changed_size_sequence_format_or_scale(verifier, offset):
    raw = packet()
    raw[offset] ^= 1
    with pytest.raises(ValueError):
        verifier["decode"](raw, 3)

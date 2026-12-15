"""Exercise PTQ admission and command construction using only synthetic receipts."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/analysis"))
    import stardist_equalize_ptq as ptq

    monkeypatch.setattr(ptq.subprocess, "run", lambda *a, **k: pytest.fail("unexpected vendor run"))
    return ptq


def test_worker_parses_on_pinned_python(driver):
    for module in (driver, driver.v4, driver.bie):
        ast.parse(Path(module.__file__).read_text(encoding="utf8"), feature_version=7)


def test_engineering_receipt_requires_all_heads_instances_and_fields(driver):
    def field(i):
        def heads():
            return {
                "probability": {"elements": 25600, "allclose": True},
                "distance": {"elements": 819200, "allclose": True},
            }

        return {
            "field": str(i),
            "source_sha256": str(i),
            "passed": True,
            "original_vs_archive": {"passed": True},
            "converted_vs_archive": {"passed": True},
            "vs_ancestor_instances": {"passed": True},
            "heads": heads(),
            "vs_ancestor_heads": heads(),
        }

    fields = [field(i) for i in range(16)]
    members = [{"id": str(i), "source_sha256": str(i)} for i in range(16)]
    driver.check_fields(fields, members)
    with pytest.raises(ValueError, match="Incomplete"):
        driver.check_fields(fields[:-1], members)
    with pytest.raises(ValueError, match="failing"):
        driver.check_fields(fields[::-1], members)
    for group in ("heads", "vs_ancestor_heads"):
        fields[0][group]["distance"]["elements"] -= 1
        with pytest.raises(ValueError, match="failing"):
            driver.check_fields(fields, members)
        fields[0] = field(0)
    fields[-1]["vs_ancestor_instances"]["passed"] = False
    with pytest.raises(ValueError, match="failing"):
        driver.check_fields(fields, members)


def test_receipt_rejected_before_vendor_or_staging(driver, tmp_path):
    parity = tmp_path / "invalid.json"
    parity.write_text("{}")
    args = SimpleNamespace(
        source=tmp_path,
        placement=tmp_path,
        parity=parity,
        inputs=tmp_path,
        output=tmp_path / "out",
        parity_sha256=driver.sha(parity),
    )
    with pytest.raises(ValueError, match="provenance"):
        driver.launch(args)
    assert not args.output.exists()


def test_only_clean_training_arrays_are_visible_to_the_worker(driver, tmp_path, monkeypatch):
    rows = [{"input": f"train-{i:02d}.npy"} for i in range(12)]
    args = SimpleNamespace(
        source=tmp_path,
        placement=tmp_path,
        parity=tmp_path / "engineering.json",
        inputs=tmp_path,
        output=tmp_path / "out",
        parity_sha256=driver.PARITY,
    )
    (tmp_path / "artifacts").mkdir()
    for name in [
        "optimized.onnx",
        "parity.json",
        "screen.json",
        "vendor.json",
        "artifacts/001_model_fx_report.json",
        "artifacts/005_model_fx_report.json",
        "engineering.json",
        "inputs.json",
        "split-audit.json",
        "readout-00.npy",
        *[row["input"] for row in rows],
    ]:
        (tmp_path / name).touch()
    cmd = driver.command(args, rows)
    assert cmd[cmd.index("--network") + 1] == "none"
    assert cmd[cmd.index("--pull") + 1] == "never"
    assert driver.bie.IMAGE in cmd and "/workspace/miniconda/bin/python" in cmd
    assert cmd[-2:] == ["--generate", driver.PARITY]
    mounts = [cmd[i + 1] for i, key in enumerate(cmd) if key == "-v"]
    assert [arg.split(":/inputs/")[-1] for arg in mounts if ".npy:" in arg] == [
        row["input"] + ":ro" for row in rows
    ]
    assert not any(":/inputs:" in m or "/readout-" in m for m in mounts)
    assert [m for m in mounts if not m.endswith(":ro")] == [f"{args.output.resolve()}:/evidence"]
    args.output.mkdir()
    monkeypatch.setattr(driver, "admit", lambda *a: rows)
    with pytest.raises(FileExistsError):
        driver.launch(args)

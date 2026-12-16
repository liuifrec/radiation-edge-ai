"""Workstation convenience must not change inference selection or scientific records."""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from radiation_edge_ai import research_preferences as p
from radiation_edge_ai import research_workflow as w


def test_candidate_reads_current_settings_but_never_overwrites_them(tmp_path, monkeypatch):
    monkeypatch.delenv("RADEDGE_CANDIDATE_COMMIT", raising=False)
    settings = p.empty_preferences()
    settings["runtimes"]["plus"] = "operator.exe"
    p.save_preferences(tmp_path, settings)
    stable = p.preferences_path(tmp_path)
    original = stable.read_bytes()
    monkeypatch.setenv("RADEDGE_CANDIDATE_COMMIT", "a" * 40)
    assert p.load_preferences(tmp_path) == (settings, None)
    settings["runtimes"]["plus"] = "candidate.exe"
    p.save_preferences(tmp_path, settings)
    assert p.load_preferences(tmp_path) == (settings, None)
    assert stable.read_bytes() == original
    monkeypatch.setenv("RADEDGE_CANDIDATE_COMMIT", "../bad")
    with pytest.raises(ValueError):
        p.save_preferences(tmp_path, settings)


def clean_runtime_environment(monkeypatch):
    for variable, _ in w.RUNTIMES.values():
        monkeypatch.delenv(variable, raising=False)


def test_selection_roundtrip_is_per_model_and_keeps_research_input(tmp_path):
    preferences = p.empty_preferences()
    source = str(tmp_path / "研究 fields" / "panel.csv")
    p.remember_selection(preferences, w.SPOT, w.RESEARCH, w.NPU, source,
                         research_mode=w.RESEARCH)
    p.remember_selection(preferences, w.NASA, w.RESEARCH, w.ONNX, "NASA.csv",
                         research_mode=w.RESEARCH)
    p.remember_selection(preferences, w.SPOT, w.FROZEN, w.ARCHIVE, "",
                         research_mode=w.RESEARCH)
    p.save_preferences(tmp_path, preferences)
    restored, warning = p.load_preferences(tmp_path)
    assert warning is None
    assert restored["selections"][w.SPOT] == {
        "mode": w.FROZEN, "backend": w.ARCHIVE, "research_backend": w.NPU, "source": source}
    assert restored["selections"][w.NASA]["backend"] == w.ONNX
    assert restored["last_model"] == w.SPOT
    assert not list((tmp_path / "config").glob("*.tmp"))


def test_archival_backend_changes_preserve_saved_research_cpu_choice(tmp_path):
    preferences = p.empty_preferences()
    p.remember_selection(preferences, w.NASA, w.RESEARCH, w.ONNX, "nasa.csv",
                         research_mode=w.RESEARCH)
    p.remember_selection(preferences, w.NASA, w.FROZEN, w.ARCHIVE, "",
                         research_mode=w.RESEARCH)
    p.remember_selection(preferences, w.NASA, w.FROZEN, w.NPU, "",
                         research_mode=w.RESEARCH)
    p.save_preferences(tmp_path, preferences)
    restored, warning = p.load_preferences(tmp_path)
    assert warning is None
    selection = restored["selections"][w.NASA]
    assert selection["backend"] == w.NPU
    assert selection["research_backend"] == w.ONNX and selection["source"] == "nasa.csv"


@pytest.mark.parametrize("content", ["{broken", "[]", '{"schema":"unknown"}',
                                    json.dumps({"schema": p.SCHEMA, "runtimes": {"plus": []}})])
def test_invalid_preferences_have_visible_warning_and_do_not_execute(tmp_path, content, monkeypatch):
    path = p.preferences_path(tmp_path)
    path.parent.mkdir()
    path.write_text(content)
    monkeypatch.setattr(w.subprocess, "run", lambda *a, **k: pytest.fail("unexpected execution"))
    preferences, warning = p.load_preferences(tmp_path)
    assert preferences == p.empty_preferences()
    assert str(path) in warning and "Review Settings" in warning
    assert path.read_text() == content
    assert w.discover(tmp_path)["warnings"]


def test_missing_saved_runtime_is_not_replaced_by_a_discovered_interpreter(tmp_path, monkeypatch):
    clean_runtime_environment(monkeypatch)
    automatic = tmp_path / w.RUNTIMES["nasa"][1]
    automatic.parent.mkdir(parents=True)
    automatic.touch()
    preferences = p.empty_preferences()
    preferences["runtimes"]["nasa"] = str(tmp_path / "removed-env" / "python.exe")
    p.save_preferences(tmp_path, preferences)
    found = w.discover(tmp_path)
    assert found["runtimes"]["nasa"] is None
    assert found["runtime_sources"]["nasa"] == "Workspace Settings"


def test_explicit_environment_takes_precedence_over_saved_runtime(tmp_path, monkeypatch):
    clean_runtime_environment(monkeypatch)
    saved, explicit = tmp_path / "saved.exe", tmp_path / "explicit.exe"
    saved.touch()
    explicit.touch()
    preferences = p.empty_preferences()
    preferences["runtimes"] = {"nasa": str(saved)}
    p.save_preferences(tmp_path, preferences)
    assert w.discover(tmp_path)["runtimes"]["nasa"] == str(saved)
    monkeypatch.setenv("RADEDGE_NASA_PYTHON", str(explicit))
    found = w.discover(tmp_path)
    assert found["runtimes"]["nasa"] == str(explicit)
    assert found["runtime_sources"]["nasa"] == "Environment: RADEDGE_NASA_PYTHON"
    explicit.unlink()
    assert w.discover(tmp_path)["runtimes"]["nasa"] is None


def test_legacy_plus_runtime_source_is_named_and_explicit_overrides_win(tmp_path, monkeypatch):
    clean_runtime_environment(monkeypatch)
    interpreter = str(Path(sys.executable).resolve())
    w.Settings(kl720_python=interpreter).save(tmp_path / "config" / "desktop.json")
    found = w.discover(tmp_path)
    assert found["runtimes"]["plus"] == interpreter
    assert found["runtime_sources"]["plus"] == "Legacy desktop settings (config/desktop.json)"
    preferences = p.empty_preferences()
    preferences["runtimes"]["plus"] = interpreter
    p.save_preferences(tmp_path, preferences)
    assert w.discover(tmp_path)["runtime_sources"]["plus"] == "Workspace Settings"
    monkeypatch.setenv("RADEDGE_KL720_PYTHON", interpreter)
    assert w.discover(tmp_path)["runtime_sources"]["plus"] == "Environment: RADEDGE_KL720_PYTHON"


def test_candidate_advanced_settings_are_per_revision(tmp_path, monkeypatch):
    clean_runtime_environment(monkeypatch)
    monkeypatch.delenv("RADEDGE_CANDIDATE_COMMIT", raising=False)
    stable = tmp_path / "config/desktop.json"
    original = str(Path(sys.executable).resolve())
    w.Settings(kl720_python=original).save(stable)
    baseline = stable.read_bytes()
    replacement = tmp_path / "alternate.exe"
    replacement.touch()
    monkeypatch.setenv("RADEDGE_CANDIDATE_COMMIT", "a" * 40)
    assert w.discover(tmp_path)["runtimes"]["plus"] == original
    isolated = p.advanced_preferences_path(tmp_path)
    w.Settings(kl720_python=str(replacement)).save(isolated)
    result = w.discover(tmp_path)
    assert result["runtimes"]["plus"] == str(replacement)
    assert isolated.name in result["runtime_sources"]["plus"]
    monkeypatch.setenv("RADEDGE_CANDIDATE_COMMIT", "b" * 40)
    assert w.discover(tmp_path)["runtimes"]["plus"] == original
    assert stable.read_bytes() == baseline


def test_settings_accept_existing_executable_and_reject_missing_or_directory(tmp_path):
    assert p.checked_runtime_paths({"plus": sys.executable, "nasa": ""}) == {
        "plus": str(Path(sys.executable).resolve())}
    for value in (str(tmp_path), str(tmp_path / "missing.exe"), "bad\x00path"):
        with pytest.raises(ValueError):
            p.checked_runtime_paths({"plus": value})


def test_recent_results_are_bounded_and_deduplicated_without_touching_outputs(tmp_path):
    preferences = p.empty_preferences()
    folders = []
    for number in range(13):
        folder = tmp_path / f"run-{number}"
        folder.mkdir()
        (folder / "receipt.json").write_bytes(b"original evidence")
        folders.append(folder)
        p.remember_result(preferences, folder)
    p.remember_result(preferences, folders[5])
    assert len(preferences["recent_results"]) == p.MAX_RECENT
    assert preferences["recent_results"][0] == str(folders[5])
    assert len(set(preferences["recent_results"])) == p.MAX_RECENT
    assert all((folder / "receipt.json").read_bytes() == b"original evidence" for folder in folders)


def test_failed_atomic_save_preserves_previous_preferences(tmp_path, monkeypatch):
    preferences = p.empty_preferences()
    p.save_preferences(tmp_path, preferences)
    original = p.preferences_path(tmp_path).read_bytes()
    preferences["last_model"] = w.NASA
    def blocked(*args, **kwargs):
        raise PermissionError("test replacement failure")
    monkeypatch.setattr(Path, "replace", blocked)
    with pytest.raises(PermissionError):
        p.save_preferences(tmp_path, preferences)
    assert p.preferences_path(tmp_path).read_bytes() == original
    assert not list((tmp_path / "config").glob("*.tmp"))


def test_saved_npu_choice_remains_npu_without_a_device(tmp_path):
    from radiation_edge_ai.research_desktop import Workspace
    class Value:
        def set(self, value):
            self.value = value
    preferences = p.empty_preferences()
    p.remember_selection(preferences, w.SPOT, w.RESEARCH, w.NPU, "crop.tif",
                         research_mode=w.RESEARCH)
    view = SimpleNamespace(preferences=preferences, mode=Value(), backend=Value(), source=Value())
    Workspace.restore_selection(view, w.SPOT)
    assert view.backend.value == w.NPU
    inventory = {"data_root": str(tmp_path), "runtimes": dict.fromkeys(w.RUNTIMES),
                 "port": None, "timeout_ms": 10000}
    with pytest.raises(ValueError, match="Kneron PLUS Python"):
        w.make_job(tmp_path / "source", inventory, w.SPOT, w.RESEARCH, w.NPU, str(tmp_path))


def _check_inputs_during_release(app):
    """Tk keeps processing events, but no input change may start new work."""
    import threading

    resume = threading.Event()
    widgets = [app.demo, app.example_box, app.input_box, *app.input_buttons]
    initial = [w.instate(["disabled"]) for w in widgets]
    assert not initial[0] and not initial[1]
    observations = []
    source = app.source.get()

    def during_release():
        try:
            observations.append((app.busy, all(w.instate(["disabled"]) for w in widgets)))
            app.demo.invoke()
            app.example_box.event_generate("<<ComboboxSelected>>")
        finally:
            resume.set()

    def slow_close():
        if not resume.wait(4):
            raise RuntimeError("Tk did not dispatch the pending event")

    app.session._link = SimpleNamespace(close=slow_close)
    app.root.after(10, during_release)
    assert app.release_session()
    assert observations == [(True, True)]
    assert not app.busy and app.source.get() == source
    assert [w.instate(["disabled"]) for w in widgets] == initial


def test_real_tk_workspace_preferences_settings_and_recent_results(tmp_path, monkeypatch):
    """Exercise actual widgets/callbacks; discovery is mocked and inference is forbidden."""
    try:
        import tkinter as tk
    except ImportError as exc:
        if os.name == "nt":
            pytest.fail(f"Windows GUI test requires Tk: {exc}")
        pytest.skip("Tk is unavailable")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        if os.name == "nt":
            pytest.fail(f"Windows GUI test requires a Tk display: {exc}")
        pytest.skip("A GUI display is unavailable")
    from PIL import Image
    from radiation_edge_ai import research_desktop as desktop
    root.withdraw()
    callbacks = []
    root.report_callback_exception = lambda *exc: callbacks.append(exc)
    clean_runtime_environment(monkeypatch)
    monkeypatch.setattr(desktop, "source_checkout", lambda: tmp_path / "checkout")
    def discovery(data_root, scan=False):
        assert scan is True
        return w.discover(data_root, scan=False)
    monkeypatch.setattr(desktop, "discover", discovery)
    monkeypatch.setattr(desktop, "make_job", lambda *a, **k: pytest.fail("unexpected inference plan"))
    monkeypatch.setattr(desktop, "run_workflow", lambda *a, **k: pytest.fail("unexpected inference"))
    data = tmp_path / "external"
    app = None
    def drain():
        deadline = time.monotonic() + 4
        while app.scanning and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        root.update()
        assert not app.scanning and not callbacks
    try:
        app = desktop.Workspace(root, data)
        drain()
        assert app.backend.get() == w.NPU and str(app.start.cget("state")) == "disabled"
        _check_inputs_during_release(app)
        assert app.current == w.NASA and app.start.cget("text") == "Run on KL720"
        assert str(app.check.cget("state")) == "disabled"
        app.model.set(w.MODELS[w.SPOT][0])
        app.selected(SimpleNamespace(widget=app.selectors[0]))
        assert "11.724" in app.scope.get() and "not established" in app.scope.get()
        app.source.set("spot-crops.csv")
        app.model.set(w.MODELS[w.NASA][0])
        app.selected(SimpleNamespace(widget=app.selectors[0]))
        app.backend.set(w.ONNX)
        app.source.set("nasa-crops.csv")
        app.model.set(w.MODELS[w.SPOT][0])
        app.selected(SimpleNamespace(widget=app.selectors[0]))
        assert app.source.get() == "spot-crops.csv" and app.backend.get() == w.NPU
        app.model.set(w.MODELS[w.NASA][0])
        app.selected(SimpleNamespace(widget=app.selectors[0]))
        assert app.source.get() == "nasa-crops.csv" and app.backend.get() == w.ONNX
        app.mode.set(w.FROZEN)
        app.selected(SimpleNamespace(widget=app.selectors[1]))
        assert app.backend.get() == w.ARCHIVE and app.source.get() == ""
        app.backend.set(w.NPU)
        app.selected(SimpleNamespace(widget=app.selectors[2]))
        app.selected(SimpleNamespace(widget=app.selectors[1]))
        assert app.backend.get() == w.NPU
        app.mode.set(w.RESEARCH)
        app.selected(SimpleNamespace(widget=app.selectors[1]))
        assert app.backend.get() == w.ONNX and app.source.get() == "nasa-crops.csv"
        app.runtime_vars["nasa"].set(sys.executable)
        app.save_runtime_settings()
        drain()
        assert "Workspace Settings" in app.runtime_status["nasa"].get()
        assert p.load_preferences(data)[0]["runtimes"]["nasa"] == str(Path(sys.executable).resolve())

        result = data / "research_runs" / "review-fixture"
        result.mkdir(parents=True)
        image = result / "overlay.png"
        Image.new("RGB", (4, 4), color="green").save(image)
        table = result / "measurements.csv"
        table.write_text("item_id,crop_count\nfield,3\n")
        (result / "receipt.json").write_text(json.dumps({"status": "complete",
            "items": [{"item_id": "field", "overlay": "overlay.png"}],
            "outputs": {"overlay.png": w.sha256(image), "measurements.csv": w.sha256(table)}}))
        app.review(result)
        assert app.recent.get() == str(result) and app.case.get() == "field"
        app.result_dir = None
        app.open_recent()
        assert app.result_dir == result
        row, = app.table.get_children()
        app.table.selection_set(row)
        root.update()
        assert app.case.get() == "field" and not callbacks
        app.close()
        restored, warning = p.load_preferences(data)
        assert warning is None and restored["last_model"] == w.NASA
        assert restored["recent_results"] == [str(result)]
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass

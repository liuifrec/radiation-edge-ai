"""Small workstation preferences; never an assay plan or an inference receipt."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from uuid import uuid4

SCHEMA = "research_workspace_preferences_v1"
RUNTIME_KEYS = ("nasa", "dnai", "spotiflow", "plus")
MAX_RECENT = 10


def candidate_revision():
    revision = os.environ.get("RADEDGE_CANDIDATE_COMMIT", "")
    if revision and not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Invalid development candidate revision")
    return revision


def preferences_path(data_root):
    revision = candidate_revision()
    name = f"research_workspace-{revision}.json" if revision else "research_workspace.json"
    return Path(data_root).expanduser().resolve() / "config" / name


def advanced_preferences_path(data_root, *, for_read=False):
    """Seed candidates from legacy settings until they save their own copy."""
    config = Path(data_root).expanduser().resolve() / "config"
    revision = candidate_revision()
    if revision:
        path = config / f"desktop-{revision}.json"
        # Settings.save resolves the destination before its atomic replacement.
        if path.is_symlink():
            raise ValueError("Candidate settings must have their own file")
        if not for_read or path.exists():
            return path
    return config / "desktop.json"


def empty_preferences():
    return {"schema": SCHEMA, "last_model": "", "selections": {}, "runtimes": {},
            "recent_results": []}


def _text(value):
    return isinstance(value, str) and len(value) <= 4096 and not any(
        char in value for char in ("\x00", "\n", "\r"))


def _checked(value):
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("Unrecognized workspace preferences format")
    result = empty_preferences()
    if _text(value.get("last_model")):
        result["last_model"] = value["last_model"]
    selections, runtimes = value.get("selections", {}), value.get("runtimes", {})
    recent = value.get("recent_results", [])
    if not isinstance(selections, dict) or not isinstance(runtimes, dict) or not isinstance(recent, list):
        raise ValueError("Invalid workspace preference fields")
    for model, selection in selections.items():
        if not _text(model) or not isinstance(selection, dict):
            raise ValueError("Invalid saved model selection")
        fields = ("mode", "backend", "research_backend", "source")
        if any(not _text(selection.get(key, "")) for key in fields):
            raise ValueError("Invalid saved input or backend")
        result["selections"][model] = {key: selection.get(key, "") for key in fields}
    for kind in RUNTIME_KEYS:
        path = runtimes.get(kind, "")
        if not _text(path):
            raise ValueError("Invalid saved runtime path")
        if path:
            result["runtimes"][kind] = path
    for path in recent:
        if not _text(path):
            raise ValueError("Invalid recent results path")
        if path and path not in result["recent_results"]:
            result["recent_results"].append(path)
    result["recent_results"] = result["recent_results"][:MAX_RECENT]
    return result


def load_preferences(data_root):
    """Return settings plus a visible warning for damaged or inaccessible settings."""
    path = preferences_path(data_root)
    try:
        if candidate_revision() and not path.exists():
            # Seed from the operator's configuration. All writes are isolated.
            path = path.with_name("research_workspace.json")
        if not path.exists():
            return empty_preferences(), None
        if path.stat().st_size > 128 * 1024:
            raise ValueError("Workspace preferences exceed 128 KiB")
        return _checked(json.loads(path.read_text(encoding="utf-8-sig"))), None
    except (OSError, ValueError, UnicodeError) as exc:
        return empty_preferences(), f"Could not load {path}: {exc}. Review Settings before running."


def save_preferences(data_root, preferences):
    path = preferences_path(data_root)
    checked = _checked(preferences)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(checked, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def remember_selection(preferences, model, mode, backend, source, *, research_mode):
    """Archived-panel selections preserve the model's research input and backend."""
    previous = preferences["selections"].get(model, {})
    preferences["last_model"] = model
    preferences["selections"][model] = {
        "mode": mode, "backend": backend,
        "research_backend": backend if mode == research_mode else previous.get("research_backend", ""),
        "source": source if mode == research_mode else previous.get("source", source),
    }


def remember_result(preferences, folder):
    folder = Path(folder).expanduser().resolve(strict=True)
    if not folder.is_dir():
        raise ValueError("Recent results must name a directory")
    path = str(folder)
    preferences["recent_results"] = [path] + [
        old for old in preferences["recent_results"] if old != path
    ][:MAX_RECENT - 1]


def checked_runtime_paths(values):
    """Only an explicit Settings save validates newly selected executable files."""
    result = {}
    for kind in RUNTIME_KEYS:
        value = values.get(kind, "")
        if not _text(value):
            raise ValueError(f"Choose an existing {kind} Python executable")
        if value.strip():
            path = Path(value.strip()).expanduser().resolve()
            if not path.is_file():
                raise ValueError(f"{kind}: Python executable does not exist: {path}")
            result[kind] = str(path)
    return result

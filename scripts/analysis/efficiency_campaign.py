"""Run a frozen acquisition schedule serially and authenticate its per-trial checkpoints."""

import argparse
import contextlib
import json
import math
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from run_efficiency_trial import digest, load, trial


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, obj):
    """The lock ensures a single writer; readers see only complete JSON."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    temporary.replace(path)


@contextlib.contextmanager
def exclusive(file):
    """An OS lock is released even when the coordinator crashes."""
    with file.open("a+b") as f:
        if not f.tell():
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def directory_bytes(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def schedule(path, expected, root):
    if digest(path) != expected:
        raise ValueError("Frozen schedule SHA256 differs")
    data = load(path)
    if data["schema"] != "efficiency_schedule_v1" or not data["trials"]:
        raise ValueError("Unknown or empty schedule")
    if not 0 < data["max_elapsed_s"] <= 21600 or not 0 < data["max_growth_bytes"] <= 20 * 1024**3:
        raise ValueError("Schedule exceeds measurement envelope")
    ids, folders = set(), set()
    for row in data["trials"]:
        name = row["id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name.casefold() in ids:
            raise ValueError("Invalid or duplicate trial id")
        ids.add(name.casefold())
        out = (root / row["out"]).resolve()
        if (
            root not in out.parents
            or out == root / "coordinator"
            or root / "coordinator" in out.parents
            or any(out == p or out in p.parents or p in out.parents for p in folders)
        ):
            raise ValueError("Output not unique or not safely below campaign root")
        folders.add(out)
        if row["backend"] not in ("cpu", "kl720") or row["boundary"] not in ("fresh", "resident"):
            raise ValueError("Unknown backend or lifecycle")
        if not row["events"] > 0 or not math.isfinite(row["timeout_s"]) or row["timeout_s"] <= 0:
            raise ValueError("Invalid event count or trial ceiling")
        for key in ("input_sha256", "reference_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", row[key]):
                raise ValueError(f"Missing sealed {key}")
    return data


def args_for(spec, row, root, seconds, growth):
    def path(name):
        value = row.get(name, spec.get(name))
        return Path(value) if value is not None else None

    return SimpleNamespace(
        boundary=row["boundary"],
        model=row["model"],
        backend=row["backend"],
        input=path("input"),
        references=path("references"),
        reference_sha256=row["reference_sha256"],
        data_root=path("data_root"),
        out=(root / row["out"]).resolve(),
        timeout_s=seconds,
        python=path("python"),
        plus_python=path("plus_python"),
        port=row.get("port", spec.get("port")),
        events=row["events"],
        runner_arg=row.get("runner_args", []),
        growth_guard_bytes=growth,
    )


def previous(checkpoint, row, root, seal):
    done = load(checkpoint)
    if done["schedule_sha256"] != seal or done["trial_id"] != row["id"]:
        raise ValueError("Ledger entry belongs to another schedule")
    if (
        done.get("trial_sha256")
        and digest(root / row["out"] / "trial.json") != done["trial_sha256"]
    ):
        raise ValueError(f"Changed result for {row['id']}")
    return done


def run(spec, seal, root, max_trials=None):
    state = root / "coordinator"
    state.mkdir(exist_ok=True)
    with exclusive(state / "measurement.lock"):
        return run_locked(spec, seal, root, state, max_trials)


def run_locked(spec, seal, root, state, max_trials):
    seal_path = state / "identity.json"
    if seal_path.exists():
        if load(seal_path)["schedule_sha256"] != seal:
            raise ValueError("This campaign directory belongs to a different frozen schedule")
    else:
        atomic_json(seal_path, {"schedule_sha256": seal, "opened": now()})
    elapsed = spec.get("prior_measurement_s", 0)
    count = 0
    quarantined = {}
    for row in spec["trials"]:
        name = row["id"]
        route = (row["model"], row["backend"])
        begin = state / (name + ".started.json")
        finish = state / (name + ".finished.json")
        if finish.exists():
            done = previous(finish, row, root, seal)
            elapsed += done["charged_s"]
            if row["backend"] == "kl720" and done["status"] in ("failed", "interrupted"):
                quarantined[route] = name
            continue
        if max_trials is not None and count >= max_trials:
            break
        started = begin.exists()
        out = (root / row["out"]).resolve()
        result = out / "trial.json"
        if out.exists() and not started:
            raise ValueError(f"Unclaimed output directory for {name}")
        if route in quarantined and not started:
            atomic_json(
                finish,
                {
                    "trial_id": name,
                    "schedule_sha256": seal,
                    "end_utc": now(),
                    "charged_s": 0,
                    "status": "held_after_physical_failure",
                    "trial_sha256": None,
                    "error": "Physical route quarantined by " + quarantined[route],
                },
            )
            continue
        remaining_s = spec["max_elapsed_s"] - elapsed
        remaining_bytes = spec["max_growth_bytes"] - directory_bytes(root)
        reserve = row.get("reserve_bytes", spec.get("reserve_bytes", 0))
        if not started and (
            remaining_s <= 0
            or remaining_bytes <= reserve
            or shutil.disk_usage(root).free <= reserve + 256 * 1024**2
        ):
            print("Measurement budget reached before " + name, flush=True)
            return 3
        if started:
            # A return from a previous controller must never trigger another physical inference.
            init = load(begin)
            if init["schedule_sha256"] != seal:
                raise ValueError("Interrupted trial belongs to another schedule")
            charged = init["timeout_s"]
            status = "interrupted"
            error = "Reservation recovered after coordinator interruption; charged its complete time ceiling"
        else:
            seconds = min(row["timeout_s"], remaining_s)
            args = args_for(spec, row, root, seconds, remaining_bytes)
            if (
                digest(args.input) != row["input_sha256"]
                or digest(args.references) != row["reference_sha256"]
            ):
                raise ValueError(f"Frozen membership or scientific reference changed for {name}")
            atomic_json(
                begin,
                {
                    "trial_id": name,
                    "schedule_sha256": seal,
                    "start_utc": now(),
                    "timeout_s": seconds,
                },
            )
            t = time.monotonic()
            error = None
            try:
                status = "complete" if trial(args) == 0 else "failed"
            except (ValueError, OSError, KeyError, RuntimeError, TypeError) as exc:
                status = "failed"
                error = f"{type(exc).__name__}: {exc}"
            charged = time.monotonic() - t
        h = digest(result) if result.is_file() else None
        atomic_json(
            finish,
            {
                "trial_id": name,
                "schedule_sha256": seal,
                "end_utc": now(),
                "charged_s": charged,
                "status": status,
                "error": error,
                "trial_sha256": h,
            },
        )
        if row["backend"] == "kl720" and status != "complete":
            quarantined[route] = name
        elapsed += charged
        count += 1
        print(
            json.dumps({"trial": name, "status": status, "charged_total_s": round(elapsed, 2)}),
            flush=True,
        )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "analyze", "check"))
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--max-trials", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = args.campaign_root.resolve(strict=True)
    spec = schedule(args.schedule, args.sha256, root)
    if args.action == "check":
        for row in spec["trials"]:
            for k, h in (("input", "input_sha256"), ("references", "reference_sha256")):
                if digest(Path(row[k])) != row[h]:
                    raise ValueError(f"Changed {k} in {row['id']}")
        print(f"Validated {len(spec['trials'])} scheduled trials")
        return 0
    if args.action == "analyze":
        from efficiency_tables import analyze

        if args.out is None:
            parser.error("analyze requires --out NEW")
        analyze(spec, args.sha256, root, args.out.resolve())
        return 0
    return run(spec, args.sha256, root, args.max_trials)


if __name__ == "__main__":
    sys.exit(main())

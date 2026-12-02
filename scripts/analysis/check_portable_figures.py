"""Render the copied figure package twice in a temporary directory with archive reads denied."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

GUARD = """
import json, os, runpy, sys
from pathlib import Path
roots = [Path(v).resolve() for v in json.loads(sys.argv[1])]
def audit(event, args):
    if event.startswith("socket.connect"):
        raise RuntimeError("Network access from figure renderer")
    if event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes)):
        name = os.fsdecode(args[0])
        if name.startswith(("\\\\\\\\.\\\\", "\\\\\\\\?\\\\GLOBALROOT")):
            raise RuntimeError("Device access from figure renderer")
        path = Path(os.path.abspath(name))
        if any(path.is_relative_to(root) for root in roots):
            raise RuntimeError("Attempt to read excluded storage: " + str(path))
sys.addaudithook(audit)
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(package, python, deny, out, exact):
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="microscopy-reader-") as scratch:
        working = Path(scratch)
        copy = working / "reader"
        shutil.copytree(package, copy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        denied = [str(p.resolve()) for p in deny]
        env = {**os.environ, "MPLCONFIGDIR": str(working / "mpl"), "MPLBACKEND": "Agg"}
        runs = []
        results = []
        for label in ("first", "second"):
            output = working / label
            commands = [["build.py", str(i), "--out", str(output)] for i in range(1, 7)] + [
                ["verify.py", "--out", str(output), *(["--exact"] if exact else [])]
            ]
            for cmd in commands:
                child = subprocess.run(
                    [str(python), "-I", "-B", "-c", GUARD, json.dumps(denied), *cmd],
                    cwd=copy,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                if child.returncode:
                    raise RuntimeError(child.stdout + child.stderr)
                runs.append({"pass": label, "command": cmd, "stdout": child.stdout.strip()})
            results.append({p.name: digest(p) for p in sorted(output.iterdir())})
        if len(results[0]) != 18 or results[0] != results[1]:
            raise ValueError("The two clean renders differ")
        shutil.copytree(working / "first", out / "figures")
        files = {
            p.relative_to(copy).as_posix(): digest(p)
            for p in sorted(copy.rglob("*"))
            if p.is_file()
        }
        receipt = {
            "package_files_sha256": files,
            "outputs_sha256": results[0],
            "excluded_file_roots": denied,
            "python": str(python),
            "working_directory": scratch,
            "require_original_renderer_bytes": exact,
            "network_connections_blocked": True,
            "commands": runs,
        }
        (out / "verification.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf8"
        )
        return len(results[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument(
        "--python", type=Path, required=True, help="independently installed plotting runtime"
    )
    parser.add_argument("--deny", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    print(
        check(args.package, args.python.resolve(), args.deny, args.out, args.exact),
        "outputs verified twice",
    )

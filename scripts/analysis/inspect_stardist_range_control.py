"""Record which range controls the pinned KL720 wrapper and lower-level flow actually accept."""

import ast
import hashlib
import json
import sys
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output):
    wrapper_path = Path("/workspace/ktc/toolchain.py")
    native_path = Path("/workspace/miniconda/lib/python3.7/site-packages/sys_flow/run.py")
    module = ast.parse(wrapper_path.read_bytes())
    imports = [
        n
        for n in ast.walk(module)
        if isinstance(n, ast.ImportFrom)
        and n.module == "sys_flow.run"
        and any(a.name == "gen_fx_model" and a.asname == "gen_fx_model_v1" for a in n.names)
    ]
    if (
        not imports
        or sha(native_path) != "e6a85ae2241d1d90fa6f060e438ed9d513ee9f62d0f2b5b1bbb42a2a554a8393"
    ):
        raise ValueError("Changed lower-level target or dispatch")
    (model,) = [n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "ModelConfig"]
    (tree,) = [n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "analysis"]
    (native,) = [
        n
        for n in ast.parse(native_path.read_bytes()).body
        if isinstance(n, ast.FunctionDef) and n.name == "gen_fx_model"
    ]
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "gen_fx_model_v1"
    ]
    if (
        len(calls) != 1
        or sha(wrapper_path) != "e37d836d52651a3bc897b432e916ad36b77f9acd6a8c3b72f651a5ff3acb566a"
    ):
        raise ValueError("Different KL720 wrapper dispatch")
    root = native_path.parent
    templates = {}
    for path in sorted(root.glob("template/*.json")):
        if "user_config" in path.name or "constraint" in path.name:
            data = json.loads(path.read_bytes())
            templates[path.name] = {
                "sha256": sha(path),
                "structure": data,
            }
    terms = (
        "quan_config",
        "quant_config",
        "user_config",
        "set_constraint",
        "constraint_file",
        "get_layer_clamped_map",
        'node_config["radix"]',
        'node_config["scale"]',
        "op2dp[op_name]",
    )
    references = {}
    for path in sorted(root.glob("**/*.py")):
        matched = [
            (i, line.strip())
            for i, line in enumerate(
                path.read_text(encoding="utf8", errors="replace").splitlines(), 1
            )
            if any(term in line.lower() for term in terms)
        ]
        if matched:
            references[str(path.relative_to(root))] = {"sha256": sha(path), "references": matched}
    result = {
        "wrapper_sha256": sha(wrapper_path),
        "wrapper_parameters": [arg.arg for arg in tree.args.args],
        "kl720_dispatch_keywords": [kw.arg for kw in calls[0].keywords],
        "native_module": "sys_flow.run",
        "native_function": native.name,
        "native_sha256": sha(native_path),
        "native_parameters": [arg.arg for arg in native.args.args],
        "constraint_templates": templates,
        "source_references": references,
    }
    with output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    run(Path(sys.argv[1]))

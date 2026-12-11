import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np


def paired_suite():
    root = Path(__file__).resolve().parents[2]

    source = root / "experiments/plot_wb_bed_diagnostics.py"

    original = source.read_text()
    tree = ast.parse(original)

    required = {
        "resolve_path",
        "normalize_name",
        "H5Archive",
    }

    nodes = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and node.name in required
    ]

    if {node.name for node in nodes} != required:
        raise RuntimeError("Historical reader definitions not found")

    namespace = {
        "__name__": "isolated_h5_reader",
        "__file__": str(source),
        "Path": Path,
        "np": np,
        "h5py": h5py,
        "PROJECT_ROOT": root,
        "NX": 64,
        "NY": 64,
        "DX": 5.0 / 64,
        "DY": 5.0 / 64,
        "X_MIN": -2.5,
        "X_MAX": 2.5,
        "Y_MIN": -2.5,
        "Y_MAX": 2.5,
        "GRAVITY": 1.0,
    }

    module = ast.Module(body=nodes, type_ignores=[])

    exec(
        compile(module, str(source), "exec"),
        namespace,
    )

    return SimpleNamespace(
        diag=SimpleNamespace(
            H5Archive=namespace["H5Archive"]
        ),
        GAUSSIAN_CASES=[
            "hill_left",
            "hill_center",
            "hill_right",
        ],
        OOD_CASES=[
            "two_hills",
            "narrow_tall",
            "elongated_ridge",
            "rotated_ridge",
            "multi_hill",
        ],
        provenance={
            "source": str(source),
            "sha256": hashlib.sha256(
                source.read_bytes()
            ).hexdigest(),
        },
    )

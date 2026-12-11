#!/usr/bin/env python3
"""Lightweight launcher for REV-02G MPS probe v3.

Bypasses utils/__init__.py's eager TensorFlow import without changing the
repository. Requires JAX_PLATFORMS=mps.
"""
from __future__ import annotations

import importlib.machinery
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
REV_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REV_DIR))

if os.environ.get("JAX_PLATFORMS", "").lower() not in ("mps", "metal"):
    raise SystemExit("Set JAX_PLATFORMS=mps before launching this GPU probe.")

utils_dir = ROOT / "utils"
if not utils_dir.is_dir():
    raise FileNotFoundError(f"Expected project utils directory: {utils_dir}")

if "utils" not in sys.modules:
    package = types.ModuleType("utils")
    package.__package__ = "utils"
    package.__path__ = [str(utils_dir)]
    package.__file__ = str(utils_dir / "__init__.py")
    package.__spec__ = importlib.machinery.ModuleSpec(
        "utils", loader=None, is_package=True
    )
    package.__spec__.submodule_search_locations = [str(utils_dir)]
    sys.modules["utils"] = package

from rev02g_metal_probe_v3 import main

if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""Process-local HY4 kernels and version-checked vLLM 0.33 modules."""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

ROOT = Path(__file__).parent
ACTIVE = False
LIBRARY_DIR = None


@cache
def _orders():
    return json.loads((ROOT / "experts.json").read_text())


def expert_order(layer):
    return _orders()[layer - 1]


class _CoreModules:
    def __init__(self, files):
        self.files = files

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.files:
            return importlib.util.spec_from_file_location(fullname, self.files[fullname])
        return None


def _verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"unexpected vLLM 0.33 source: {path}")


def _prepare(directory, manifest):
    source = Path(importlib.util.find_spec("vllm").origin).parent.parent
    for name, (before, _) in manifest.items():
        _verify(source / name, before)
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, directory / name)
    subprocess.run(["patch", "--batch", "--silent", "--fuzz=0", "-p1",
                    "-i", str(ROOT / "core.patch")], cwd=directory, check=True)
    for name, (_, after) in manifest.items():
        _verify(directory / name, after)
    for kernel in ("pair_rms", "peer36", "tp_row", "tp_index", "tp_scatter", "tp_heads"):
        subprocess.run(["hipcc", "-std=c++17", "-O3", "--offload-arch=gfx938",
                        "-fPIC", "-shared", "-x", "hip", str(ROOT / f"{kernel}.hip"),
                        "-o", str(directory / f"lib{kernel}.so")], check=True)
    import hcu_adapter

    plans = Path(hcu_adapter.__file__).parent / "kernels" / "hy4_gfx938_64.json"
    dest = directory / "plans" / "gfx938_64"
    dest.mkdir(parents=True)
    for shape, solution in json.loads(plans.read_text()).items():
        (dest / f"{shape}.plan").write_text(solution + "\n")


def install(inherited):
    global ACTIVE, LIBRARY_DIR, _lifetime
    manifest = json.loads((ROOT / "core.json").read_text())
    if not inherited:
        _lifetime = tempfile.TemporaryDirectory(prefix="hy4-decode-")
        directory = Path(_lifetime.name)
        _prepare(directory, manifest)
        os.environ["_HCU_HY4_DECODE"] = str(directory)
    else:
        directory = Path(inherited)
    files = {}
    for name, (_, digest) in manifest.items():
        module = name[:-3].replace("/", ".")
        if module in sys.modules:
            raise RuntimeError(f"{module} imported before HY4 bootstrap")
        _verify(directory / name, digest)
        files[module] = directory / name
    sys.meta_path.insert(0, _CoreModules(files))
    LIBRARY_DIR = directory
    ACTIVE = True

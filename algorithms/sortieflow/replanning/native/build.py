"""Build the standalone double-precision kernel. No Python or NumPy ABI dependency."""

import hashlib
import tempfile
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
SOURCE = HERE / "score.cpp"
BUILD = PROJECT / "tmp" / "heuristic_native"
FLAGS = [
    "-std=c++17",
    "-O3",
    "-fno-fast-math",
    "-ffp-contract=off",
    "-fno-exceptions",
    "-fno-rtti",
    "-shared",
]


def library():
    tag = hashlib.sha256(SOURCE.read_bytes() + str(FLAGS).encode()).hexdigest()[:16]
    return BUILD / ("score_" + tag + (".dll" if sys.platform == "win32" else ".so"))


def build():
    BUILD.mkdir(parents=True, exist_ok=True)
    import importlib.util

    spec = importlib.util.find_spec("ziglang")
    local = Path(spec.origin).with_name("zig.exe" if os.name == "nt" else "zig") if spec else None
    env = dict(
        os.environ,
        ZIG_GLOBAL_CACHE_DIR=str(Path(tempfile.gettempdir()) / "sf-zig-global"),
        ZIG_LOCAL_CACHE_DIR=str(Path(tempfile.gettempdir()) / "sf-zig-local"),
    )
    if (local and local.exists()) or shutil.which("zig"):
        cmd = [
            str(local) if (local and local.exists()) else "zig",
            "cc",
            "-x",
            "c++",
            "-nostdlib++",
        ]
    else:
        cmd = [os.environ.get("CXX", "clang++")]
    if os.name != "nt":
        cmd += ["-fPIC"]
    target = library()
    if not target.exists():
        subprocess.run(
            cmd + FLAGS + [str(SOURCE), "-o", target.name], cwd=BUILD, env=env, check=True
        )
    print(target)


if __name__ == "__main__":
    build()

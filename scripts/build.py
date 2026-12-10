"""Build a native standalone VisiTrack distribution in a clean environment."""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
VERSION = re.compile(r"v?([0-9]+\.[0-9]+\.[0-9]+)(?:-(?:rc|beta|alpha)[0-9A-Za-z.-]*)?")
BUILD = ROOT / "build"
PYTHON_VERSION = (3, 11)


def run(*command: str | Path, cwd: Path = ROOT, env: dict[str, str] | None = None) -> None:
    subprocess.run([str(arg) for arg in command], cwd=cwd, env=env, check=True)


def write_version(version: str, base: str) -> None:
    (BUILD / "release-version.txt").write_text(version + "\n", encoding="utf-8")
    numeric = (*map(int, base.split(".")), 0)
    fields = {
        "FileDescription": "VisiTrack",
        "FileVersion": version,
        "OriginalFilename": "visitrack.exe",
        "ProductName": "VisiTrack",
        "ProductVersion": version,
    }
    strings = ", ".join(f"StringStruct({key!r}, {value!r})" for key, value in fields.items())
    (BUILD / "version-info.txt").write_text(
        f"VSVersionInfo(ffi=FixedFileInfo(filevers={numeric!r}, prodvers={numeric!r}, OS=0x40004, fileType=1),"
        f" kids=[StringFileInfo([StringTable('040904B0', [{strings}])]),"
        " VarFileInfo([VarStruct('Translation', [1033, 1200])])])\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--version", help="Archive version, normally the Git tag.")
    parser.add_argument("--skip-frontend", action="store_true", help="Reuse a production build already present in frontend/dist.")
    parser.add_argument("--windowed", action="store_true", help="Build without a visible Windows console.")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARN"), default="INFO")
    args = parser.parse_args()
    if sys.platform not in {"linux", "win32"} or platform.machine().lower() not in {"amd64", "x86_64"}:
        parser.error("Build natively on Windows x64 or Linux x64.")
    if sys.version_info[:2] != PYTHON_VERSION:
        parser.error("Build with Python 3.11.")
    if args.windowed and sys.platform != "win32":
        parser.error("--windowed is available only on Windows.")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = (args.version or project["version"]).removeprefix("v")
    match = VERSION.fullmatch(version)
    if not match or match[1] != project["version"]:
        parser.error("The tag's numeric version must match pyproject.toml, e.g. v2.0.0 or v2.0.0-rc.1.")

    for directory in (BUILD, ROOT / "dist"):
        if directory.exists():
            shutil.rmtree(directory)
    BUILD.mkdir()
    write_version(version, match[1])

    frontend = ROOT / "frontend"
    if not args.skip_frontend:
        npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
        if npm is None:
            parser.error("Node.js and npm are required to build the frontend.")
        run(npm, "ci", "--no-audit", "--no-fund", cwd=frontend)
        run(npm, "run", "build", cwd=frontend)
    if not (frontend / "dist" / "index.html").is_file():
        parser.error("Build the frontend before using --skip-frontend.")

    venv = BUILD / "venv"
    run(sys.executable, "-m", "venv", venv)
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(python, "-m", "pip", "install", "--only-binary=:all:", "--no-deps",
        "-r", ROOT / "packaging" / f"requirements-{args.variant}.txt")
    run(python, "-m", "pip", "install", "--only-binary=:all:",
        "-c", ROOT / "packaging" / "constraints.txt",
        "-r", ROOT / "requirements-backend.txt",
        "-r", ROOT / "requirements-ml.txt",
        "-r", ROOT / "packaging" / "requirements-build.txt")
    run(python, "-m", "pip", "check")
    wheel_variant = "cpu" if args.variant == "cpu" else "cu121"
    run(python, "-c",
        f"import torch, torchvision; assert torch.__version__.endswith('+{wheel_variant}') "
        f"and torchvision.__version__.endswith('+{wheel_variant}')")
    env = {**os.environ, "VISITRACK_BUILD_WINDOWED": "1" if args.windowed else "0"}
    run(python, "-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", args.log_level,
        ROOT / "packaging" / "visitrack.spec", env=env)


if __name__ == "__main__":
    main()

# -*- mode: python ; coding: utf-8 -*-

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

root = Path(SPECPATH).parent
backend = root / "backend"
migrations = backend / "migrations"
datas = [
    (str(root / "frontend" / "dist"), "frontend/dist"),
    (str(migrations / "env.py"), "backend/migrations"),
    (str(migrations / "script.py.mako"), "backend/migrations"),
    *[(str(script), "backend/migrations/versions") for script in (migrations / "versions").glob("*.py")],
    (str(root / "build" / "release-version.txt"), "visitrack"),
    # MTCNN opens models/../data/*.pt, so models/ must also exist on disk.
    *collect_data_files("facenet_pytorch", includes=["data/*.pt", "models/mtcnn.py"], include_py_files=True),
    *collect_data_files("tzdata"),
    *copy_metadata("torch"),
    *copy_metadata("torchvision"),
    *copy_metadata("facenet-pytorch"),
]
# Torch's maintained hook handles its libraries and CUDA wheel dependencies.
# Torchvision loads its operators by filename instead of importing them.
binaries = collect_dynamic_libs("torchvision", search_patterns=["*.so", "*.pyd", "*.dll"])
hiddenimports = [
    # Passlib resolves the bcrypt handler from a string in its registry.
    "passlib.handlers.bcrypt",
    "backend.main", "uvicorn.logging", "uvicorn.lifespan.on", "uvicorn.lifespan.off",
    *collect_submodules("uvicorn.loops"),
    *collect_submodules("uvicorn.protocols"),
]
analysis = Analysis(
    [str(root / "scripts" / "frozen_entry.py")],
    pathex=[str(root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["pytest", "tkinter", "matplotlib", "IPython", "notebook", "pandas", "scipy", "tensorboard"],
)
pyz = PYZ(analysis.pure)
exe = EXE(
    pyz, analysis.scripts, [],
    exclude_binaries=True,
    name="visitrack",
    console=os.environ.get("VISITRACK_BUILD_WINDOWED") != "1",
    version=str(root / "build" / "version-info.txt") if sys.platform == "win32" else None,
    upx=False,
)
coll = COLLECT(exe, analysis.binaries, analysis.datas, upx=False, name="visitrack")

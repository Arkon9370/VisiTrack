"""Entry point used by the PyInstaller spec."""

import multiprocessing
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    multiprocessing.freeze_support()

    if sys.argv[1:2] == ["--job-worker"]:
        from backend.worker import main

        raise SystemExit(main(sys.argv[2:]))

    if sys.stdout is None or sys.stderr is None:
        from visitrack.resources import default_data_dir

        data_dir = Path(os.getenv("VISITRACK_DATA_DIR", default_data_dir())).expanduser()
        data_dir.mkdir(parents=True, exist_ok=True)
        log = (data_dir / "launcher.log").open("a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = log

    from visitrack.__main__ import main

    main()

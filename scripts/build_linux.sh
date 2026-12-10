#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${VISITRACK_BUILD_PYTHON:-python3.11}" "$repo_dir/scripts/build.py" "$@"

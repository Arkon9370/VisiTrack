# Build and release standalone VisiTrack

Use this guide to build, verify, and publish native x64 PyInstaller distributions. GitHub Actions runs the official release builds on Ubuntu 22.04 and Windows. Windows and Linux builds require their matching operating system.

## Contents

1. [Build locally](#build-locally)
2. [Test the workflow](#test-the-workflow)
3. [Set the version and tag](#set-the-version-and-tag)
4. [Verify and reassemble archives](#verify-and-reassemble-archives)
5. [Diagnose a build](#diagnose-a-build)
6. [Related documents](#related-documents)

## Build locally

Use Python 3.11, x64 Node.js 22.22.1 from [.nvmrc](.nvmrc), npm, and an internet connection for the package registries. Linux also needs binutils. Ubuntu 22.04 under WSL 2 matches the official Linux build baseline. A newer distribution can produce a local bundle that requires newer host libraries.

```bash
scripts/build_linux.sh --variant cpu
./dist/visitrack/visitrack --version
./dist/visitrack/visitrack --selftest --device cpu
python3.11 scripts/archive_release.py --variant cpu --tag v2.0.0 --split
```

```powershell
.\scripts\build_windows.ps1 --variant cpu
.\dist\visitrack\visitrack.exe --version
.\dist\visitrack\visitrack.exe --selftest --device cpu
py -3.11 scripts/archive_release.py --variant cpu --tag v2.0.0 --split
```

The build recreates root `build/` and `dist/`. Save earlier outputs elsewhere before rebuilding. It builds the frontend with `npm ci` and `npm run build`, creates an isolated Python environment, and stages the executable in `dist/visitrack/`. Archives and per-build checksums go in `dist/release/`. Use `--variant cuda` for the CUDA 12.1 wheels. Expect multi-GB transfers and several additional GB of build storage for CUDA. Use `--skip-frontend` only when a current Vite production build is already present.

The maintained spec uses one-directory output on both variants and disables UPX. A custom CPU-only one-file spec can be used when longer startup and temporary extraction are acceptable. CUDA should stay in one-directory mode. Windows builds show the console by default. Use `--windowed` for a custom Windows build that writes launcher output to `launcher.log` in the user data directory. The tagged workflow uses console builds.

The model downloaded through **System** is external to the archive. The self-test uses an isolated temporary database, the packaged frontend, a synthetic input, and CPU inference without downloaded weights. It also validates admin setup and an actual background worker.

To build on Ubuntu 22.04 from a newer WSL 2 host, build the frontend on the host and run the Python build in an Ubuntu 22.04 container. This example uses a portable Python already installed by `uv` and a dedicated pip cache. Run it from the repository root on Linux x64.

```bash
(cd frontend && npm ci && npm run build)
uv python install 3.11.18
python_dir=$(dirname "$(dirname "$(readlink -f "$(uv python find --managed-python 3.11.18)")")")
mkdir -p "$HOME/.cache/visitrack-build-pip"
docker run --rm --workdir /src \
  --mount "type=bind,src=$PWD,dst=/src" \
  --mount "type=bind,src=$python_dir,dst=/opt/python,readonly" \
  --mount "type=bind,src=$HOME/.cache/visitrack-build-pip,dst=/pip-cache" \
  -e "BUILD_UID=$(id -u)" -e "BUILD_GID=$(id -g)" \
  -e HOME=/tmp -e PIP_CACHE_DIR=/pip-cache ubuntu:22.04 \
  sh -ec 'apt-get update && apt-get install -y --no-install-recommends binutils ca-certificates
    exec setpriv --reuid="$BUILD_UID" --regid="$BUILD_GID" --clear-groups \
      /opt/python/bin/python3.11 scripts/build.py --variant cpu --skip-frontend'
```

## Test the workflow

The workflow must be present on the repository's default branch before manual dispatch is available. Push the branch under test, then run the following once that prerequisite is met.

```bash
gh workflow run release.yml --ref packaging/pyinstaller
gh run list --workflow release.yml --event workflow_dispatch --limit 1
gh run watch <run-id> --exit-status
gh run download <run-id> --dir standalone-artifacts
```

A manual run builds, tests, and uploads the four platform and device combinations as workflow artifacts. Only a tag push triggers the release job. CUDA smoke tests hide GPU devices and verify automatic CPU fallback. Verify actual CUDA use on an NVIDIA-equipped machine by starting the CUDA build with `--device auto` and checking the device reported at startup.

## Set the version and tag

1. Keep the release version in [pyproject.toml](pyproject.toml) and [visitrack/__init__.py](visitrack/__init__.py) in sync. Update the frontend package version and its lockfile when the product version changes. Update the FastAPI API version only when appropriate for the API contract.
2. Merge the tested changes before tagging. The tag's numeric version must match `pyproject.toml`. For a pre-release use, for example, `v2.0.0-rc.1`.
3. From the versioned commit, create and push the tag.

   ```bash
   git tag v2.0.0
   git push origin v2.0.0
   ```

After all four smoke tests pass, Actions verifies the uploaded assets, creates the GitHub Release with generated notes and any reassembly commands, and attaches `SHA256SUMS.txt`. Tags containing `-rc`, `-beta`, or `-alpha` are marked as pre-releases.

## Verify and reassemble archives

Download the complete archive or every numbered part for the chosen build, plus `SHA256SUMS.txt`. For manually dispatched artifacts, use the corresponding per-build `.sha256` instead. An archive larger than 1,900 MiB is published as raw numbered chunks. Join verified chunks in numeric order before extracting.

```bash
sha256sum --ignore-missing -c SHA256SUMS.txt
cat visitrack-v2.0.0-linux-x64-cuda.tar.gz.part-* > visitrack-v2.0.0-linux-x64-cuda.tar.gz
tar -xzf visitrack-v2.0.0-linux-x64-cuda.tar.gz
```

```powershell
$name = 'visitrack-v2.0.0-windows-x64-cuda.zip'
$parts = Get-ChildItem "$name.part-*" | Sort-Object Name
$checksums = @{}
Get-Content SHA256SUMS.txt | ForEach-Object {
    $hash, $file = $_ -split '  ', 2
    $checksums[$file] = $hash
}
if ($parts.Count -eq 0) { throw 'No archive parts found' }
$expected = @($checksums.Keys | Where-Object { $_ -like "$name.part-*" })
if ($parts.Count -ne $expected.Count) { throw 'Missing archive parts' }
foreach ($part in $parts) {
    if ((Get-FileHash -LiteralPath $part.FullName -Algorithm SHA256).Hash -ne $checksums[$part.Name]) {
        throw "Checksum mismatch for $($part.Name)"
    }
}
$out = [IO.File]::Create((Join-Path (Get-Location) $name))
try {
    foreach ($part in $parts) {
        $in = $part.OpenRead()
        try { $in.CopyTo($out) } finally { $in.Dispose() }
    }
} finally { $out.Dispose() }
Expand-Archive -Path $name -DestinationPath .
```

The GitHub release notes use the actual version and filename. For an unsplit archive, check its single checksum and extract it directly.

## Diagnose a build

| Symptom | Action |
| --- | --- |
| Import or library fails only in the frozen app. | Rebuild with `--log-level DEBUG`. Inspect `build/visitrack/warn-visitrack.txt` and the startup traceback. Add a targeted hidden import or data entry to [packaging/visitrack.spec](packaging/visitrack.spec). |
| Linux reports a missing GLIBC symbol. | Rebuild on Ubuntu 22.04 or another compatible system. Check shared-library dependencies with `ldd`. A local build on a newer system can depend on newer glibc symbols. |
| The archive exceeds GitHub's per-file limit. | Archive with `--split`. Confirm every part is smaller than 2 GiB and that the build uploads its per-build checksum. |
| A CUDA build runs on CPU. | Check the startup device line, installed NVIDIA driver, and GPU support. See the driver minimum in [README](README.md#standalone-windows-and-linux-builds). |
| Windows blocks the executable. | Verify the checksum and consult the system's policy for unsigned applications. Use a console build when diagnosing startup. |
| A model is missing or its checksum fails. | Prepare the baseline through **System**, or copy the official file offline. The first download and later logs are kept in the per-user data directory. |

Use an extracted archive outside the checkout to check for missing files. The local Linux CPU archive measured 258 MiB and passed the self-test in an offline Ubuntu 22.04 container without Python. To repeat the check, mount the extracted `visitrack` directory read-only:

```bash
docker run --rm --network none \
  -v "$PWD/dist/visitrack:/opt/visitrack:ro" \
  ubuntu:22.04 /opt/visitrack/visitrack --selftest --device cpu
```

## Related documents

- [README](README.md)
- [Docker deployment](DOCKER.md)
- [Operations](docs/OPERATIONS.md)

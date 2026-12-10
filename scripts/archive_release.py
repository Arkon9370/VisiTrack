"""Archive a native PyInstaller build and prepare checksummed release assets."""

from __future__ import annotations

import argparse
import hashlib
import os
import tarfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from build import ROOT, VERSION

PART_SIZE = 1900 * 1024**2
CHUNK_SIZE = 1024**2
ASSET_LIMIT = 2 * 1024**3


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split_archive(archive: Path, part_size: int) -> list[Path]:
    parts = []
    with archive.open("rb") as stream:
        while chunk := stream.read(min(CHUNK_SIZE, part_size)):
            part = archive.with_name(f"{archive.name}.part-{len(parts) + 1:03d}")
            with part.open("xb") as target:
                remaining = part_size
                while chunk:
                    target.write(chunk)
                    remaining -= len(chunk)
                    chunk = stream.read(min(CHUNK_SIZE, remaining)) if remaining else b""
            parts.append(part)
    archive.unlink()
    return parts


def archive_release(variant: str, version: str, *, split: bool = False) -> None:
    windows = os.name == "nt"
    platform = "windows" if windows else "linux"
    bundle = ROOT / "dist" / "visitrack"
    executable = bundle / ("visitrack.exe" if windows else "visitrack")
    if not executable.is_file() or (not windows and not os.access(executable, os.X_OK)):
        raise SystemExit(f"Build a native executable first. Expected an executable at {executable}.")
    output = ROOT / "dist" / "release"
    output.mkdir(exist_ok=True)
    extension = ".zip" if windows else ".tar.gz"
    archive = output / f"visitrack-v{version.removeprefix('v')}-{platform}-x64-{variant}{extension}"
    if archive.exists() or list(output.glob(f"{archive.name}.part-*")):
        raise SystemExit(f"Archive output already exists for {archive.name}. Rebuild or clear that output first.")
    if windows:
        with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=5) as target:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    target.write(path, path.relative_to(bundle.parent).as_posix())
    else:
        with tarfile.open(archive, "x:gz", compresslevel=5) as target:
            target.add(bundle, arcname=bundle.name)
    size = archive.stat().st_size
    print(f"{archive.name}: {size:,} bytes", flush=True)
    if size > PART_SIZE and not split:
        raise SystemExit("Archive exceeds 1,900 MiB. Enable --split for GitHub Releases.")
    assets = split_archive(archive, PART_SIZE) if size > PART_SIZE else [archive]
    if any(asset.stat().st_size >= ASSET_LIMIT for asset in assets):
        raise SystemExit("At least one release asset exceeds GitHub's per-file upload limit.")
    manifest = output / f"{archive.name}.sha256"
    manifest.write_text("".join(f"{checksum(path)}  {path.name}\n" for path in assets), encoding="ascii")


def combine(directory: Path, tag: str) -> None:
    expected = [
        f"visitrack-{tag}-{platform}-x64-{variant}{extension}"
        for platform, extension in (("linux", ".tar.gz"), ("windows", ".zip"))
        for variant in ("cpu", "cuda")
    ]
    hashes = []
    notes = ["## Downloads", "", "Choose the CPU archive unless you need NVIDIA CUDA. Verify the downloaded files using `SHA256SUMS.txt`."]
    for label in expected:
        manifest = directory / f"{label}.sha256"
        lines = manifest.read_text(encoding="ascii").splitlines()
        files = [line.split("  ", 1) for line in lines]
        permitted = [label] if len(files) == 1 else [f"{label}.part-{i:03d}" for i in range(1, len(files) + 1)]
        if not files or [pair[1] for pair in files] != permitted:
            raise SystemExit(f"Unexpected release asset names in {manifest}.")
        for digest, name in files:
            asset = directory / name
            if asset.stat().st_size >= ASSET_LIMIT or checksum(asset) != digest:
                raise SystemExit(f"Release asset failed size or checksum verification: {name}")
        hashes.extend(lines)
        if len(files) > 1:
            notes.extend(["", f"Reassemble `{label}` from all numbered parts before extraction.", ""])
            if label.endswith(".zip"):
                notes.extend([
                    "```powershell",
                    f"$parts = Get-ChildItem '{label}.part-*' | Sort-Object Name",
                    f"$out = [IO.File]::Create((Join-Path (Get-Location) '{label}'))",
                    "try { foreach ($part in $parts) { $in = $part.OpenRead(); try { $in.CopyTo($out) } finally { $in.Dispose() } } } finally { $out.Dispose() }",
                    "```",
                ])
            else:
                notes.extend(["```bash", f"cat {label}.part-* > {label}", "```"])
    (directory / "SHA256SUMS.txt").write_text("\n".join(hashes) + "\n", encoding="ascii")
    (directory / "release-notes.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    for label in expected:
        (directory / f"{label}.sha256").unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--split", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--variant", choices=("cpu", "cuda"))
    mode.add_argument("--combine", type=Path, metavar="DIRECTORY")
    args = parser.parse_args()
    if not VERSION.fullmatch(args.tag):
        parser.error("Use a semantic version, such as v2.0.0 or v2.0.0-rc.1.")
    if args.combine is not None:
        combine(args.combine, "v" + args.tag.removeprefix("v"))
    else:
        archive_release(args.variant, args.tag, split=args.split)


if __name__ == "__main__":
    main()

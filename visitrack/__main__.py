from __future__ import annotations

import argparse
import io
import ipaddress
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .resources import default_data_dir, resource_path


def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def open_browser(url: str) -> None:
    if not frozen() or sys.platform != "linux":
        webbrowser.open(url)
        return
    # System browsers need the host libraries, outside the bootloader's search path.
    bundled_path = os.environ.pop("LD_LIBRARY_PATH", None)
    original_path = os.environ.get("LD_LIBRARY_PATH_ORIG")
    if original_path is not None:
        os.environ["LD_LIBRARY_PATH"] = original_path
    try:
        webbrowser.open(url)
    finally:
        if bundled_path is None:
            os.environ.pop("LD_LIBRARY_PATH", None)
        else:
            os.environ["LD_LIBRARY_PATH"] = bundled_path


def load_environment() -> None:
    from dotenv import load_dotenv

    if not frozen():
        load_dotenv(Path.cwd() / ".env")
    data = Path(os.getenv("VISITRACK_DATA_DIR", default_data_dir())).expanduser()
    load_dotenv(data / ".env")


def _npm() -> str:
    command = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if command is None:
        raise RuntimeError("Install Node.js 22 and npm, then run visitrack serve again.")
    return command


def build_frontend(force: bool) -> None:
    root = resource_path("frontend")
    build = root / "dist" / "index.html"
    if frozen():
        if not build.is_file():
            raise RuntimeError("The packaged web app is missing. Extract the complete release archive again.")
        return
    sources = list((root / "src").rglob("*")) + [root / "index.html", root / "package-lock.json", root / "vite.config.ts"]
    if not force and build.is_file() and all(path.stat().st_mtime <= build.stat().st_mtime for path in sources if path.is_file()):
        return
    if not (root / "package-lock.json").is_file():
        raise RuntimeError("Use an editable install from a VisiTrack checkout containing frontend/package-lock.json.")
    npm = _npm()
    print("Building the local web app…", flush=True)
    if not (root / "node_modules" / "vite" / "package.json").is_file() or force:
        subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=root, check=True)
    subprocess.run([npm, "run", "build"], cwd=root, check=True)


def tls_files(directory: Path, address: str) -> tuple[Path, Path]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    directory.mkdir(parents=True, exist_ok=True)
    cert_file, key_file = directory / "local.pem", directory / "local-key.pem"
    addresses: list[x509.GeneralName] = [
        x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
        x509.IPAddress(ipaddress.ip_address("::1")),
    ]
    if address not in {"0.0.0.0", "127.0.0.1", "::1", "::", "localhost"}:
        try:
            addresses.append(x509.IPAddress(ipaddress.ip_address(address)))
        except ValueError:
            addresses.append(x509.DNSName(address))
    if cert_file.is_file() and key_file.is_file():
        current = x509.load_pem_x509_certificate(cert_file.read_bytes())
        names = current.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        if all(name in names for name in addresses) and current.not_valid_after_utc > datetime.now(timezone.utc):
            return cert_file, key_file
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "VisiTrack local")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
        .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=90)).add_extension(x509.SubjectAlternativeName(addresses), critical=False)
        .sign(key, hashes.SHA256())
    )
    fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
        ))
    cert_file.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    return cert_file, key_file


def bind_server(host: str, port: int) -> socket.socket:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    listener = socket.socket(family, socket.SOCK_STREAM)
    try:
        if sys.platform == "win32":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host, port))
        return listener
    except OSError:
        listener.close()
        raise


def serve(args: argparse.Namespace) -> None:
    import errno

    import uvicorn

    if args.tls_name:
        allowed = os.getenv("VISITRACK_ALLOWED_HOSTS", "localhost,127.0.0.1,::1")
        os.environ["VISITRACK_ALLOWED_HOSTS"] = f"{allowed},{args.tls_name}"
    from backend.db import SessionLocal, init_db
    from backend.models import AdminUser
    from backend.security import signing_secret
    from core.config import settings

    local = args.host in {"localhost", "127.0.0.1", "::1"}
    if args.host == "localhost":
        args.host = "127.0.0.1"
    if not local and (not args.https or settings.mock_ml):
        raise RuntimeError("LAN mode requires --https and the real recognition configuration.")
    if not local and (settings.jwt_secret in {"dev-secret-change-me", "change-me-in-prod"}
                      or (settings.jwt_secret and len(settings.jwt_secret) < 32)):
        raise RuntimeError("LAN mode requires a strong JWT secret. Leave JWT_SECRET unset to use a generated key.")
    if not local:
        signing_secret()
        init_db()
        with SessionLocal() as db:
            if not db.query(AdminUser).filter_by(role="ADMIN", is_active=True).first():
                raise RuntimeError("Create an administrator locally before enabling LAN access.")
    build_frontend(args.rebuild)
    if frozen() or args.device:
        from core.device import device_name

        try:
            import torch

            selected = device_name(torch)
            reason = {"cuda": "CUDA is available", "mps": "Apple MPS is available"}.get(selected)
            if selected == "cpu":
                reason = "CPU requested" if settings.device == "cpu" else "no usable accelerator detected"
            print(f"Inference device: {selected} ({reason}).", flush=True)
        except (ImportError, OSError, RuntimeError) as exc:
            print(f"ML device unavailable: {exc}", file=sys.stderr)
    if frozen():
        from core.embedder import weights_file

        if not settings.model_path and not weights_file().is_file():
            print(f"Baseline weights missing. Open System → Download baseline weights, or copy the official file to {weights_file()}.", flush=True)
    address = args.host if args.host not in {"0.0.0.0", "::", "127.0.0.1"} else "localhost"
    browser_address = f"[{address}]" if ":" in address else address
    cert_path, key_path = None, None
    if args.https:
        cert_file, key_file = tls_files(settings.data_dir / "tls", args.tls_name or args.host)
        cert_path, key_path = str(cert_file), str(key_file)
        print("The browser may ask you to trust the local self-signed certificate.")
    try:
        listener = bind_server(args.host, args.port)
    except OSError as exc:
        if not frozen() or (exc.errno != errno.EADDRINUSE and getattr(exc, "winerror", 0) not in {10013, 10048}):
            raise
        listener = bind_server(args.host, 0)
    with listener:
        port = listener.getsockname()[1]
        url = f"{'https' if args.https else 'http'}://{browser_address}:{port}"
        print(f"VisiTrack is starting at {url}", flush=True)
        server = uvicorn.Server(uvicorn.Config(
            "backend.main:app", host=args.host, port=port, ws_max_size=5 * 1024**2,
            proxy_headers=False, ssl_certfile=cert_path, ssl_keyfile=key_path,
        ))

        def open_when_ready() -> None:
            for _ in range(300):
                if server.started:
                    open_browser(url)
                    return
                time.sleep(0.15)

        if not args.no_browser:
            threading.Thread(target=open_when_ready, daemon=True).start()
        server.run(sockets=[listener])
        if not server.started:
            raise RuntimeError("The local server did not start. Check the preceding error.")


def diagnostics() -> list[str]:
    from core.config import settings
    from core.device import device_name
    from core.embedder import BASELINE_SOURCE, weights_file

    lines = []
    lines.append(f"Python {sys.version.split()[0]} · supported versions 3.10–3.12")
    if sys.version_info[:2] not in {(3, 10), (3, 11), (3, 12)}:
        lines.append("Use Python 3.10–3.12 for the pinned FaceNet dependencies.")
    try:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(dir=settings.data_dir):
            lines.append(f"Writable data directory: {settings.data_dir}")
    except OSError as exc:
        lines.append(f"Data directory unavailable: {exc}. Set VISITRACK_DATA_DIR to a writable folder.")
    try:
        import facenet_pytorch  # noqa: F401
        import torch

        lines.append(f"Torch {torch.__version__} · device {device_name(torch)} · CUDA {torch.cuda.is_available()} · MPS {torch.backends.mps.is_available()}")
    except (ImportError, OSError, RuntimeError) as exc:
        lines.append(f"ML unavailable: {exc}. Install requirements-ml.txt in this environment.")
    weights = weights_file()
    if weights.is_file():
        lines.append(f"Baseline weights: {weights} ({weights.stat().st_size:,} bytes)")
    else:
        lines.append(f"Baseline weights missing. Use System → Download baseline weights, or place the official file at {weights}.")
        lines.append(BASELINE_SOURCE)
    if frozen():
        lines.append("Frontend: bundled production build")
    else:
        lines.append(f"Frontend build tools: {_npm() if shutil.which('npm') or shutil.which('npm.cmd') else 'install Node.js 22 and npm to build'}")
    lines.append("Camera access: open the kiosk on localhost and allow the browser to use the camera. Check the OS camera privacy settings if prompted.")

    return lines


def main() -> None:
    from . import __version__

    for stream in (sys.stdout, sys.stderr):
        # Windows code pages lack characters such as arrows, and piped output would crash on them.
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")
    argv = sys.argv[1:]
    if frozen() and (not argv or argv[0] not in {"serve", "doctor", "create-admin", "migrate", "backup", "restore", "--version"}):
        argv = ["serve", *argv]
    parser = argparse.ArgumentParser(prog="visitrack", description="Operate your local face-attendance app.")
    release_version = resource_path("visitrack", "release-version.txt")
    version = release_version.read_text(encoding="utf-8").strip() if frozen() and release_version.is_file() else __version__
    parser.add_argument("--version", action="version", version=f"VisiTrack {version}")
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("serve", help="Build and launch the local application.")
    start.add_argument("--host", default="127.0.0.1")
    start.add_argument("--port", type=int, help="HTTP port (VISITRACK_PORT or 8000 by default, 0 picks a free port).")
    start.add_argument("--https", action="store_true")
    start.add_argument("--tls-name", help="Name or address that LAN clients use to reach this laptop.")
    start.add_argument("--no-browser", action="store_true")
    start.add_argument("--device", choices=("auto", "cpu", "cuda"))
    start.add_argument("--models-dir", type=Path, help="Directory for downloaded baseline weights.")
    start.add_argument("--selftest", action="store_true", help="Check the web server, worker and CPU inference offline.")
    start.add_argument("--rebuild", action="store_true")
    commands.add_parser("doctor", help="Check installation, hardware and model files.")
    admin = commands.add_parser("create-admin", help="Create an admin independently of the web setup.")
    admin.add_argument("--username", required=True)
    migration = commands.add_parser("migrate", help="Run Alembic migrations and optionally import the legacy ledger.")
    migration.add_argument("--legacy", type=Path)
    migration.add_argument("--timezone")
    backup = commands.add_parser("backup", help="Archive the local database and model files while the server is stopped.")
    backup.add_argument("path", type=Path)
    backup.add_argument("--include-datasets", action="store_true")
    restore = commands.add_parser("restore", help="Restore an archive to a new local data directory.")
    restore.add_argument("path", type=Path)
    restore.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "serve" and args.selftest:
            from .selftest import run

            run(args.device or "cpu")
            return
        load_environment()
        if args.command == "serve":
            if args.device:
                os.environ["DEVICE"] = args.device
            if args.models_dir:
                os.environ["VISITRACK_MODELS_DIR"] = str(args.models_dir.expanduser().resolve())
            if args.port is None:
                args.port = int(os.getenv("VISITRACK_PORT", "8000"))
            if not 0 <= args.port <= 65535:
                raise ValueError("Port must be between 0 and 65535.")
            serve(args)
        elif args.command == "doctor":
            print("\n".join(diagnostics()))
        elif args.command == "create-admin":
            from scripts.create_admin import create_admin

            create_admin(args.username)
        elif args.command == "migrate":
            from backend.db import init_db

            if args.legacy:
                from scripts.migrate_legacy import migrate_legacy

                if not args.timezone:
                    parser.error("--legacy requires --timezone for the timestamps in the original store")
                print("Imported people and events:", migrate_legacy(args.legacy, args.timezone))
            else:
                init_db()
                print("Database migrations applied.")
        elif args.command == "backup":
            from .maintenance import make_backup

            make_backup(args.path, args.include_datasets)
            print(f"Backup written to {args.path}")
        elif args.command == "restore":
            from .maintenance import restore_backup

            restore_backup(args.path, args.data_dir)
            print(f"Restored to {args.data_dir.resolve()}. Set VISITRACK_DATA_DIR to that path before starting.")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"VisiTrack: {exc}\n")


if __name__ == "__main__":
    main()

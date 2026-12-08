# Run VisiTrack with Docker

Use this guide to run VisiTrack locally with Docker Compose and keep its database and model files across container replacements. The CPU image is the default. The container serves the API and compiled web app on the same port. The host browser handles the webcam.

## Contents

1. [Prerequisites](#prerequisites)
2. [Start on a fresh machine](#start-on-a-fresh-machine)
3. [Configuration](#configuration)
4. [Data, models and backups](#data-models-and-backups)
5. [NVIDIA GPU option](#nvidia-gpu-option)
6. [Logs and stopping the app](#logs-and-stopping-the-app)
7. [Troubleshooting](#troubleshooting)
8. [Related documents](#related-documents)

## Prerequisites

- Docker Engine with the Compose plugin, or Docker Desktop in Linux-container mode. This guide uses Compose v2.20 or later.
- A checkout of this repository and a browser that can access the webcam. Run Compose commands from the repository root. Docker builds the frontend and installs Python dependencies, so Node and Python are unnecessary on the host.
- Budget approximately 380–470 MB of network transfer and 1.5–2.5 GB of free Docker storage for a fresh CPU build, excluding data and model weights. Face recognition requires model weights. Download the 112 MB baseline once or copy a verified local file. The figures for a cold build are estimates.
- The CPU image was built on Ubuntu 26.04 under WSL 2 (Linux amd64), using Docker Engine 29.10.1 and Compose 5.8.1. Docker reports 340 MB of compressed image content and 1.58 GB of local image disk usage. Other hosts and architectures have not been tested.

## Start on a fresh machine

1. Build and start the CPU service.

   ```bash
   docker compose build
   docker compose up -d --wait
   ```

2. Create the first administrator from inside the container. Enter a new password when prompted. A browser connecting through Docker's bridge cannot use the web setup because the app requires that request to originate on the container's loopback interface.

   ```bash
   docker compose exec visitrack python -m visitrack create-admin --username admin
   ```

3. Open [VisiTrack](http://localhost:8000) and sign in. Use **System** to download the baseline weights or follow the offline installation steps below.
4. Grant webcam access in the browser. Enroll a consenting person, then use **Open kiosk** to record attendance. Use **Reports** to review and export records.

The default port is published on the host's loopback interface. To use another machine's webcam with a remotely hosted instance, the browser needs a secure origin such as HTTPS. This Compose setup targets a browser on the Docker host.

## Configuration

The tracked sample is [docker/compose.env.example](docker/compose.env.example). Copy it outside the repository or to an ignored filename such as `.env.docker.local`, edit it, and add `--env-file .env.docker.local` after `docker compose` in every command. Alternatively, export the values in your shell. Compose also reads its usual project `.env` for interpolation when no explicit file is supplied. Only the settings selected in the Compose file are sent to the service.

| Variable | Default | Purpose |
| --- | --- | --- |
| `VISITRACK_PORT` | `8000` | Published port on host loopback. |
| `VISITRACK_STORAGE` | `visitrack-data` | Compose-managed volume. Set it to an existing absolute path or a path starting with `./` for a bind mount. |
| `VISITRACK_DOCKER_UID`, `VISITRACK_DOCKER_GID` | `10001` each | Numeric user and group IDs built into the image. For a bind mount on Linux, use the owner IDs of a dedicated writable directory and rebuild. Keep both IDs nonzero. |
| `VISITRACK_CONTAINER_DATA_DIR` | `/data` | Directory inside the persistent mount. Use a subdirectory of `/data` when running a restored installation. |
| `VISITRACK_TIMEZONE` | Empty | Select an IANA zone such as `Asia/Kolkata` for attendance. Set this explicitly if the container's local time zone differs from the site's. |
| `VISITRACK_LOG_LEVEL` | `INFO` | Application log level. |

Use a private Compose override to pass other application settings. For example, set `VISITRACK_ENCRYPTION_KEY_FILE` to the container path of a read-only mounted key file. Make the file readable by the container user and store a protected copy of the key separately. See the [application configuration reference](README.md#configuration).

## Data, models and backups

The Compose volume holds SQLite, the generated signing secret, and any datasets, training outputs, logs and model weights created by VisiTrack. The image contains the application and runtime dependencies. Use a dedicated storage location for each unrelated deployment and run only one VisiTrack instance per data directory.

- **Model weights.** To install offline, put the official `20180402-114759-vggface2.pt` file in `models/` under the container data directory. The app verifies the baseline checksum. For the default running deployment, the following POSIX shell commands copy a local file using the application user.

  ```bash
  docker compose exec visitrack mkdir -p /data/models
  docker compose exec -T visitrack sh -c 'umask 077; cat > /data/models/20180402-114759-vggface2.pt' < 20180402-114759-vggface2.pt
  ```

- **Datasets.** Upload an archive from the browser. For the local-folder importer, the path must be visible to the container. Use a private override to add a read-only input mount, for example at `/imports`. The app writes the imported copy to its data directory. For Kaggle, the standard image supports importing an archive procured outside the container. Downloads from within the app require the optional Kaggle CLI and credentials.
- **Back up an installation.** The built-in backup covers SQLite and registered model weights. Pass `--include-datasets` if you need datasets in the archive. Keep job artifacts and the installation's configuration and encryption key separately. Protect backup files as sensitive data.

  ```bash
  docker compose stop
  docker compose run --rm --no-deps visitrack python -m visitrack backup /data/visitrack-backup.zip
  docker compose cp visitrack:/data/visitrack-backup.zip ./visitrack-backup.zip
  docker compose up -d --wait
  ```

- **Restore into fresh storage.** Use a new Compose project with a new named volume and an unused host port. The built-in restore rewrites registered checkpoint paths for the destination. A copied database may contain old absolute paths. Use this workflow to move an installation and keep the original storage intact. Supply the same encryption key if the database contains encrypted data. Job outputs are outside the archive.

  ```bash
  export VISITRACK_STORAGE=visitrack-data
  export VISITRACK_CONTAINER_DATA_DIR=/data/restored
  export VISITRACK_PORT=8001
  docker compose -p visitrack-restored run --rm --no-deps -T visitrack sh -c \
    'umask 077; cat > /data/visitrack-backup.zip && python -m visitrack restore /data/visitrack-backup.zip --data-dir "$VISITRACK_DATA_DIR"' < visitrack-backup.zip
  docker compose -p visitrack-restored up -d --wait
  ```

  These backup and restore examples use a POSIX shell. Choose an archive filename that does not already exist when taking a new backup. If the archive records a custom `MODEL_VERSION`, set the same value in the service environment with a private Compose override. The container starts Uvicorn directly, so it does not load the `.env` emitted by the restore CLI.

The runtime image contains the application source without the checkout's Git metadata. Training runs in this image leave the Git revision field empty.

## NVIDIA GPU option

This optional overlay targets Linux amd64 NVIDIA containers, including a compatible WSL 2 Docker setup. It uses PyTorch 2.2.2 and Torchvision 0.17.2 with the CUDA 12.1 runtime. It requires a compatible driver and the NVIDIA Container Toolkit. Budget roughly 2.7–3.2 GB of network transfer for a cold GPU build and 6–9 GB of free Docker storage. The GPU build and runtime have not been tested for this setup.

```bash
docker compose -f compose.yaml -f compose.gpu.yaml build
docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait
docker compose -f compose.yaml -f compose.gpu.yaml exec visitrack python -m visitrack doctor
```

Use both files for subsequent GPU commands. The overlay uses the same service and persistent volume as the CPU configuration for a given Compose project. To switch back, run `docker compose up -d --wait` with the default file only.

## Logs and stopping the app

```bash
docker compose ps
docker compose logs --tail=100 -f visitrack
docker compose exec visitrack python -m visitrack doctor
docker compose stop
```

`stop` keeps the container and its persistent data. Use `docker compose up -d --wait` to start it again. Avoid passing `--volumes` to `docker compose down` for an installation you want to keep.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Docker reports the port is already in use. | Stop the conflicting listener if appropriate, or set `VISITRACK_PORT` and open the new port. |
| The browser says to create the admin from this laptop. | Use the interactive `create-admin` command above and reload the sign-in page. |
| The service cannot write to `/data`. | Check ownership and permissions for a bind mount. Use the default named volume or configure the build IDs for a dedicated directory. |
| The health check passes but recognition reports missing weights. | Open **System** and prepare the baseline. The health check verifies that the application and database respond. |
| The webcam preview is unavailable. | Open the published local URL in the host browser. Check the site's camera permissions and the operating system's camera access. |
| Attendance dates use the wrong time zone. | Set `VISITRACK_TIMEZONE`, recreate the service, and check the time zone in Settings. A time zone already saved in Settings can override the environment default. |
| CUDA is unavailable. | Check that both Compose files were loaded and the Docker host can expose an NVIDIA device. Use the CPU service while diagnosing the GPU setup. |

## Related documents

- [Project README](README.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Operations](docs/OPERATIONS.md)
- [Security](SECURITY.md)
- [Privacy](PRIVACY.md)

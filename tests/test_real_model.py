"""End-to-end recognition with the real detector and FaceNet weights, on CPU.

Skipped unless `python -m scripts.fetch_test_assets` has been run.
"""

import io

import pytest
from PIL import Image, ImageEnhance, ImageOps

from scripts.fetch_test_assets import ASSETS, assets_dir

pytest.importorskip("facenet_pytorch")
pytestmark = pytest.mark.skipif(
    not all((assets_dir() / name).is_file() for name in ASSETS),
    reason="run python -m scripts.fetch_test_assets first",
)
FRAME = (640, 480)


def jpeg(image):
    stream = io.BytesIO()
    image.save(stream, "JPEG", quality=92)
    return ("frame.jpg", stream.getvalue(), "image/jpeg")


@pytest.fixture()
def app(temp_data_dir, monkeypatch, request):
    monkeypatch.setenv("VISITRACK_MODELS_DIR", str(assets_dir()))
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("LIVENESS_ENABLED", "0")
    client = request.getfixturevalue("client")
    headers = request.getfixturevalue("admin_headers")
    from backend.recognition_service import get_detector

    class App:
        def __init__(self):
            self.faces = {name: self.head(name) for name in ("collins", "chawla")}

        def head(self, name):
            """Cut the portrait down to the head, with the face box filling the middle half."""
            portrait = Image.open(assets_dir() / f"{name}.jpg").convert("RGB")
            portrait.thumbnail((800, 800))
            x1, y1, x2, y2 = get_detector().observe(portrait).box
            cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, y2 - y1
            return portrait.crop(tuple(int(v) for v in (cx - half, cy - half, cx + half, cy + half)))

        def frame(self, *placed):
            """Compose a webcam-sized frame from (person, size, centre x) entries."""
            canvas = Image.new("RGB", FRAME, (120, 125, 130))
            for name, size, x in placed:
                canvas.paste(self.faces[name].resize((size, size)), (x - size // 2, (FRAME[1] - size) // 2))
            return canvas

        def photos(self, name):
            front = self.frame((name, 440, 320))
            return [front, ImageOps.mirror(front), ImageEnhance.Brightness(front).enhance(0.8),
                    front.rotate(5, fillcolor=(120, 125, 130))]

        def enroll(self, display_name, photos):
            return client.post("/api/v1/recognition/register", headers=headers,
                               data={"display_name": display_name, "consent": "true"},
                               files=[("images", jpeg(photo)) for photo in photos])

        def identify(self, frame):
            return client.post("/api/v1/recognition/identify", headers=headers, files={"image": jpeg(frame)}).json()

    return App()


def test_recognition_with_the_real_model(app):
    collins, chawla = app.photos("collins"), app.photos("chawla")

    mixed = app.enroll("Mixed", collins[:2] + chawla[:2])
    assert mixed.status_code == 422 and "one person" in mixed.json()["detail"]

    enrolled = app.enroll("Eileen Collins", collins)
    assert enrolled.status_code == 201, enrolled.text
    assert enrolled.json()["count"] == 4
    assert app.enroll("Another Name", collins[:3]).status_code == 409

    seen = app.identify(ImageEnhance.Contrast(app.frame(("collins", 400, 330))).enhance(1.15))
    assert (seen["status"], seen["display_name"]) == ("success", "Eileen Collins")
    stranger = app.identify(chawla[0])
    assert stranger["status"] == "unknown"
    assert stranger["similarity"] < 0.5

    assert app.enroll("Kalpana Chawla", chawla).status_code == 201
    assert app.identify(chawla[2])["display_name"] == "Kalpana Chawla"


def test_bystander_at_the_edge_is_ignored(app):
    assert app.enroll("Eileen Collins", app.photos("collins")).status_code == 201
    frame = app.frame(("chawla", 460, 0), ("collins", 420, 420))
    result = app.identify(frame)
    x1, _y1, x2, _y2 = result["quality"]["box"]
    assert 350 < (x1 + x2) / 2 < 490
    assert (result["status"], result["display_name"]) == ("success", "Eileen Collins"), result


def test_two_equal_faces_are_refused(app):
    result = app.identify(app.frame(("collins", 310, 160), ("chawla", 310, 480)))
    assert result["status"] == "low_quality"
    assert "multiple_faces" in result["quality"]["reasons"]


def test_face_at_laptop_distance_is_accepted(app):
    assert app.enroll("Eileen Collins", app.photos("collins")).status_code == 201
    seated = app.identify(app.frame(("collins", 300, 320)))
    x1, y1, x2, y2 = seated["quality"]["box"]
    assert 0.05 < (x2 - x1) * (y2 - y1) / (FRAME[0] * FRAME[1]) < 0.08
    assert (seated["status"], seated["display_name"]) == ("success", "Eileen Collins"), seated
    distant = app.identify(app.frame(("collins", 200, 320)))
    assert "face_too_small" in distant["quality"]["reasons"]

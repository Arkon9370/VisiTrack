import numpy as np
from PIL import Image

from core.detector import primary_face, visible_areas
from core.quality import FaceQualityChecker


def test_cut_off_bystander_does_not_outrank_centred_face():
    # Raw areas are 20,925 and 14,641 pixels: the old rule picked the left edge.
    boxes = np.array([[-92, 8, 43, 163], [65, 65, 186, 186]], dtype=float)
    assert primary_face(boxes, 250, 250) == 1
    inside, ratio = visible_areas(boxes, 250, 250)
    assert inside.tolist() == [43 * 155, 121 * 121]
    assert ratio[0] < 0.35 and ratio[1] == 1


def test_nearer_person_wins_over_people_behind():
    boxes = np.array([[300, 200, 360, 270], [120, 100, 340, 380]], dtype=float)
    assert primary_face(boxes, 640, 480) == 1


def test_framing_problems_are_reported():
    image = Image.fromarray(np.random.default_rng(1).integers(60, 200, (200, 200, 3), dtype=np.uint8))
    checker = FaceQualityChecker(min_blur_score=0, min_brightness=0, max_brightness=255)
    clear = checker.assess(image, box=[50, 50, 150, 150], visible_ratio=1.0)
    assert clear.quality_passed
    assert checker.assess(image, box=[-60, 50, 60, 150], visible_ratio=0.5).reasons == ["face_cut_off"]
    assert checker.assess(image, box=[50, 50, 150, 150], visible_ratio=1.0, crowded=True).reasons == ["multiple_faces"]

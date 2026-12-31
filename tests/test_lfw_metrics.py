import numpy as np

from evaluation.lfw import attendance, enrollment, person_of


def people(count=8, photos=12, spread=0.02):
    rng = np.random.default_rng(0)
    result = {}
    for number in range(count):
        samples = np.eye(512)[number] + rng.normal(0, spread, (photos, 512))
        result[f"p{number}"] = samples / np.linalg.norm(samples, axis=1, keepdims=True)
    return result


def test_clear_cut_faces_score_perfectly():
    strangers = np.eye(512)[100:140]
    for strategy in ("max", "top_k", "mean"):
        for row in attendance(people(), strangers, strategy):
            assert row["strangers_accepted"] == 0 and row["named_as_someone_else"] == 0
            assert row["recognised"] == 1


def test_a_stranger_who_looks_enrolled_is_counted():
    enrolled = people()
    rows = attendance(enrolled, np.stack([enrolled["p0"][0], np.eye(512)[200]]), "max")
    assert all(row["strangers_accepted"] == 0.5 for row in rows)


def test_enrollment_checks_are_measured():
    result = enrollment(people())
    middle = next(row for row in result["same_photo_set"] if row["limit"] == 0.5)
    assert (middle["one_person_refused"], middle["one_wrong_photo_caught"], middle["half_and_half_caught"]) == (0, 1, 1)
    assert (result["duplicate_person_caught"], result["different_person_flagged"]) == (1, 0)


def test_names_come_from_the_folder():
    assert person_of("Eileen_Collins/Eileen_Collins_0001") == "Eileen_Collins"

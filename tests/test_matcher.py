from __future__ import annotations

import numpy as np
import pytest

from core.matcher import BruteForceIndex, build_index


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_empty_index_search_returns_empty():
    idx = BruteForceIndex(dim=4)
    assert idx.search(_unit([1, 0, 0, 0])) == []
    assert len(idx) == 0


def test_add_and_search_exact_match():
    idx = BruteForceIndex(dim=4)
    idx.add("alice", _unit([1, 0, 0, 0]))
    idx.add("bob", _unit([0, 1, 0, 0]))

    matches = idx.search(_unit([1, 0, 0, 0]), top_k=2)
    assert matches[0].identity_id == "alice"
    assert matches[0].similarity == pytest.approx(1.0, abs=1e-5)
    assert matches[1].identity_id == "bob"
    assert matches[1].similarity == pytest.approx(0.0, abs=1e-5)


def test_search_orders_by_descending_similarity():
    idx = BruteForceIndex(dim=3)
    idx.add("close", _unit([1, 0.1, 0]))
    idx.add("far", _unit([0, 1, 1]))
    idx.add("exact", _unit([1, 0, 0]))

    matches = idx.search(_unit([1, 0, 0]), top_k=3)
    ids_in_order = [m.identity_id for m in matches]
    assert ids_in_order[0] == "exact"
    assert ids_in_order[-1] == "far"


def test_re_adding_same_identity_replaces_not_duplicates():
    idx = BruteForceIndex(dim=3)
    idx.add("alice", _unit([1, 0, 0]))
    idx.add("alice", _unit([0, 1, 0]))
    assert len(idx) == 1
    matches = idx.search(_unit([0, 1, 0]))
    assert matches[0].similarity == pytest.approx(1.0, abs=1e-5)


def test_remove_identity():
    idx = BruteForceIndex(dim=3)
    idx.add("alice", _unit([1, 0, 0]))
    idx.add("bob", _unit([0, 1, 0]))
    assert idx.remove("alice") is True
    assert len(idx) == 1
    assert idx.remove("alice") is False  # already removed
    matches = idx.search(_unit([1, 0, 0]))
    assert matches[0].identity_id == "bob"


def test_top_k_limits_results():
    idx = BruteForceIndex(dim=2)
    for i in range(10):
        angle = i / 10
        idx.add(f"user_{i}", _unit([np.cos(angle), np.sin(angle)]))
    matches = idx.search(_unit([1, 0]), top_k=3)
    assert len(matches) == 3


def test_build_index_brute_force():
    idx = build_index("BRUTE_FORCE", dim=8)
    assert idx.__class__.__name__ == "BruteForceIndex"


def test_build_index_unknown_backend_raises():
    with pytest.raises(ValueError):
        build_index("NOT_A_REAL_BACKEND")


def test_build_index_pgvector_not_implemented():
    with pytest.raises(NotImplementedError):
        build_index("PGVECTOR")


def test_faiss_removal_keeps_other_embeddings():
    pytest.importorskip("faiss")
    index = build_index("FAISS", dim=3)
    index.add("remove", [1, 0, 0])
    index.add("keep", [0, 1, 0])
    assert index.remove("remove") is True
    assert index.search([0, 1, 0], top_k=1)[0].identity_id == "keep"
    index.add("keep", [0, 0, 1])
    assert index.search([0, 0, 1], top_k=1)[0].similarity == pytest.approx(1)

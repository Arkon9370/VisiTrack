"""
core/matcher.py
----------------
Abstraction over "given a query embedding, find the closest known
identities" so the search backend can be swapped via configuration
(`INDEX_BACKEND=BRUTE_FORCE|FAISS|PGVECTOR`) without touching callers.

Only `BruteForceIndex` is a full implementation here — it's O(N) per query,
correct, dependency-free (numpy only), and perfectly adequate for the
gallery sizes (tens to low hundreds of users) this project realistically
enrolls locally. `FAISSIndex` is provided but requires `faiss-cpu`/`faiss-gpu`
to be installed; it is not benchmarked against brute force in this repo
because no representative dataset/hardware benchmark has actually been run
— see evaluation/benchmark.py to produce real numbers before claiming a
speedup.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass

import numpy as np


def _to_numpy(vec) -> np.ndarray:
    """Accept numpy arrays, lists, or torch tensors without requiring torch."""
    if hasattr(vec, "detach"):  # torch.Tensor
        vec = vec.detach().cpu().numpy()
    return np.asarray(vec, dtype=np.float32)


@dataclass
class Match:
    identity_id: str
    similarity: float


class EmbeddingIndex(abc.ABC):
    """Interface for a searchable collection of (identity_id -> embedding)."""

    @abc.abstractmethod
    def add(self, identity_id: str, embedding) -> None:
        ...

    @abc.abstractmethod
    def remove(self, identity_id: str) -> bool:
        ...

    @abc.abstractmethod
    def search(self, query_embedding, top_k: int = 5) -> list[Match]:
        """Return up to `top_k` matches, sorted by descending cosine similarity."""

    @abc.abstractmethod
    def __len__(self) -> int:
        ...


class BruteForceIndex(EmbeddingIndex):
    """
    Exact 1:N cosine-similarity search via a single matrix-vector product.
    Embeddings are assumed to already be L2-normalised (as produced by
    `FaceEmbedder`), so cosine similarity reduces to a dot product.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self._ids: list[str] = []
        self._matrix: np.ndarray | None = None  # (N, dim)

    def add(self, identity_id: str, embedding) -> None:
        vec = _to_numpy(embedding).reshape(1, -1)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        if identity_id in self._ids:
            idx = self._ids.index(identity_id)
            self._matrix[idx] = vec
            return
        self._ids.append(identity_id)
        self._matrix = vec if self._matrix is None else np.vstack([self._matrix, vec])

    def remove(self, identity_id: str) -> bool:
        if identity_id not in self._ids:
            return False
        idx = self._ids.index(identity_id)
        del self._ids[idx]
        self._matrix = np.delete(self._matrix, idx, axis=0) if self._matrix is not None else None
        return True

    def search(self, query_embedding, top_k: int = 5) -> list[Match]:
        if not self._ids or self._matrix is None:
            return []
        query = _to_numpy(query_embedding).reshape(-1)
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm
        sims = self._matrix @ query  # (N,)
        order = np.argsort(-sims)[:top_k]
        return [Match(identity_id=self._ids[i], similarity=float(sims[i])) for i in order]

    def __len__(self) -> int:
        return len(self._ids)


class FAISSIndex(EmbeddingIndex):
    """
    FAISS-backed exact/approximate search. Requires `faiss-cpu` (or
    `faiss-gpu`) to be installed — not part of the default requirements
    since it's an optional scaling path (see README "Scalable Vector
    Search"). Uses an IndexFlatIP (exact inner-product search over
    L2-normalised vectors == exact cosine similarity), which is the correct
    baseline to compare an IVF/HNSW index against before claiming a
    speedup.
    """

    def __init__(self, dim: int = 512) -> None:
        try:
            import faiss  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "FAISSIndex requires the optional 'faiss-cpu' package: pip install faiss-cpu"
            ) from exc
        import faiss

        self.dim = dim
        self._faiss = faiss
        self._index = faiss.IndexFlatIP(dim)
        self._ids: list[str] = []

    def add(self, identity_id: str, embedding) -> None:
        vec = _to_numpy(embedding).reshape(1, -1)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        if identity_id in self._ids:
            # IndexFlatIP has no in-place update; rebuild is simplest and
            # correct for the modest gallery sizes this targets.
            self.remove(identity_id)
        self._ids.append(identity_id)
        self._index.add(vec.astype(np.float32))

    def remove(self, identity_id: str) -> bool:
        if identity_id not in self._ids:
            return False
        # Rebuild the index without the removed identity (IndexFlatIP does
        # not support arbitrary removal efficiently).
        keep = [i for i in self._ids if i != identity_id]
        self._ids = keep
        self._index = self._faiss.IndexFlatIP(self.dim)
        return True

    def search(self, query_embedding, top_k: int = 5) -> list[Match]:
        if not self._ids:
            return []
        query = _to_numpy(query_embedding).reshape(1, -1)
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm
        sims, idxs = self._index.search(query.astype(np.float32), min(top_k, len(self._ids)))
        return [
            Match(identity_id=self._ids[i], similarity=float(s))
            for s, i in zip(sims[0], idxs[0], strict=True)
            if i != -1
        ]

    def __len__(self) -> int:
        return len(self._ids)


def build_index(backend: str, dim: int = 512) -> EmbeddingIndex:
    backend = backend.upper()
    if backend == "BRUTE_FORCE":
        return BruteForceIndex(dim=dim)
    if backend == "FAISS":
        return FAISSIndex(dim=dim)
    if backend == "PGVECTOR":
        raise NotImplementedError(
            "PGVECTOR backend is not implemented in this repo yet — see ROADMAP.md. "
            "Use BRUTE_FORCE or FAISS."
        )
    raise ValueError(f"Unknown INDEX_BACKEND: {backend}")

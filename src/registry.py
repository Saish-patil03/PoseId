"""Stage 4A — SQLite + FAISS / NumPy Vector Registry (Embeddings Only, No Raw Images)."""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import sqlite3
import sys
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.config import RegistryConfig

logger = logging.getLogger(__name__)


def _load_faiss_if_safe() -> Optional[Any]:
    """Load FAISS when available and safe from macOS dual-libomp collisions with PyTorch."""
    if sys.platform == "darwin" and os.environ.get("POSEID_FORCE_FAISS") != "1":
        if "torch" in sys.modules or importlib.util.find_spec("torch") is not None:
            logger.info(
                "macOS detected alongside PyTorch; using normalized NumPy matrix index to avoid dual libomp collision "
                "(set POSEID_FORCE_FAISS=1 to override)."
            )
            return None
    try:
        import faiss  # type: ignore

        return faiss
    except ImportError:
        return None


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (arr / norms).astype(np.float32)


def _slugify_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    suffix = uuid.uuid4().hex[:6]
    return f"{slug or 'person'}_{suffix}"


@dataclass
class PersonSummary:
    """Public metadata for an enrolled identity."""

    person_id: str
    name: str
    sample_count: int
    created_at: str
    updated_at: str


@dataclass
class ConflictInfo:
    """Potential duplicate/near-match warning detected during enrollment."""

    person_id: str
    name: str
    similarity: float


@dataclass
class SearchScores:
    """Top-2 distinct-person cosine similarity result from the registry."""

    best_person_id: Optional[str]
    best_name: Optional[str]
    sim_1: float
    second_person_id: Optional[str]
    second_name: Optional[str]
    sim_2: float
    num_persons: int

    @property
    def margin(self) -> float:
        return float(self.sim_1 - self.sim_2)


class EmbeddingRegistry:
    """Thread-safe local SQLite + FAISS/NumPy store for multi-angle identity embeddings."""

    def __init__(self, cfg: RegistryConfig, base_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        root = base_dir if base_dir is not None else Path.cwd()
        self.db_path = Path(cfg.db_path) if Path(cfg.db_path).is_absolute() else (root / cfg.db_path)
        self.index_path = Path(cfg.index_path) if Path(cfg.index_path).is_absolute() else (root / cfg.index_path)
        self.embedding_dim = cfg.embedding_dim
        self._faiss = _load_faiss_if_safe() if cfg.use_faiss else None
        self.use_faiss = self._faiss is not None

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()

        # In-memory vector structures synchronized with SQLite
        self._template_matrix = np.zeros((0, self.embedding_dim), dtype=np.float32)
        self._template_pids: List[str] = []
        self._centroid_matrix = np.zeros((0, self.embedding_dim), dtype=np.float32)
        self._centroid_pids: List[str] = []
        self._person_names: Dict[str, str] = {}
        self._max_samples_per_person = 1

        self._faiss_template_index = None
        self._faiss_centroid_index = None

        self.rebuild_index()

    @property
    def backend_name(self) -> str:
        return "faiss" if self.use_faiss else "numpy"

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS persons (
                    person_id TEXT PRIMARY KEY,
                    name TEXT UNIQUE NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    centroid BLOB
                );

                CREATE TABLE IF NOT EXISTS embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
                    angle_tag TEXT NOT NULL DEFAULT 'general',
                    quality_score REAL NOT NULL DEFAULT 0.0,
                    embedding BLOB NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_embeddings_person_id ON embeddings(person_id);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def rebuild_index(self) -> None:
        """Reload all templates and centroids from SQLite into FAISS / NumPy structures."""
        with self._lock:
            person_rows = self._conn.execute(
                "SELECT person_id, name, sample_count, centroid FROM persons ORDER BY name ASC"
            ).fetchall()
            emb_rows = self._conn.execute(
                "SELECT person_id, embedding FROM embeddings ORDER BY id ASC"
            ).fetchall()

            person_names: Dict[str, str] = {}
            centroid_vecs: List[np.ndarray] = []
            centroid_pids: List[str] = []
            max_samples = 1

            for row in person_rows:
                pid = str(row["person_id"])
                person_names[pid] = str(row["name"])
                max_samples = max(max_samples, int(row["sample_count"]))
                blob = row["centroid"]
                if blob is not None:
                    vec = np.frombuffer(blob, dtype=np.float32).copy()
                    if vec.size == self.embedding_dim:
                        centroid_vecs.append(vec)
                        centroid_pids.append(pid)

            tmpl_vecs: List[np.ndarray] = []
            tmpl_pids: List[str] = []
            for row in emb_rows:
                pid = str(row["person_id"])
                if pid not in person_names:
                    continue
                vec = np.frombuffer(row["embedding"], dtype=np.float32).copy()
                if vec.size == self.embedding_dim:
                    tmpl_vecs.append(vec)
                    tmpl_pids.append(pid)

            self._person_names = person_names
            self._max_samples_per_person = max_samples
            self._template_pids = tmpl_pids
            self._centroid_pids = centroid_pids

            if tmpl_vecs:
                self._template_matrix = _l2_normalize_rows(np.stack(tmpl_vecs, axis=0))
            else:
                self._template_matrix = np.zeros((0, self.embedding_dim), dtype=np.float32)

            if centroid_vecs:
                self._centroid_matrix = _l2_normalize_rows(np.stack(centroid_vecs, axis=0))
            else:
                self._centroid_matrix = np.zeros((0, self.embedding_dim), dtype=np.float32)

            if self.use_faiss and self._faiss is not None:
                self._faiss_template_index = self._faiss.IndexFlatIP(self.embedding_dim)
                if len(self._template_matrix) > 0:
                    self._faiss_template_index.add(np.ascontiguousarray(self._template_matrix, dtype=np.float32))
                self._faiss_centroid_index = self._faiss.IndexFlatIP(self.embedding_dim)
                if len(self._centroid_matrix) > 0:
                    self._faiss_centroid_index.add(np.ascontiguousarray(self._centroid_matrix, dtype=np.float32))
                try:
                    self._faiss.write_index(self._faiss_template_index, str(self.index_path))
                except Exception as exc:
                    logger.debug("Could not persist FAISS index to %s: %s", self.index_path, exc)
            else:
                self._faiss_template_index = None
                self._faiss_centroid_index = None

    def _recompute_person_centroid(self, person_id: str) -> None:
        rows = self._conn.execute(
            "SELECT embedding FROM embeddings WHERE person_id = ?",
            (person_id,),
        ).fetchall()
        now_iso = datetime.now(timezone.utc).isoformat()
        if not rows:
            self._conn.execute(
                "UPDATE persons SET sample_count = 0, centroid = NULL, updated_at = ? WHERE person_id = ?",
                (now_iso, person_id),
            )
            return

        vecs = np.stack([np.frombuffer(r["embedding"], dtype=np.float32).copy() for r in rows], axis=0)
        mean_vec = vecs.mean(axis=0)
        centroid = _l2_normalize_rows(mean_vec)[0]
        self._conn.execute(
            "UPDATE persons SET sample_count = ?, centroid = ?, updated_at = ? WHERE person_id = ?",
            (len(rows), centroid.tobytes(), now_iso, person_id),
        )

    def check_conflicts(
        self,
        embeddings: np.ndarray,
        exclude_name: Optional[str] = None,
        threshold: Optional[float] = None,
    ) -> List[ConflictInfo]:
        """Warn if candidate embeddings closely match an existing different person."""
        thresh = self.cfg.conflict_threshold if threshold is None else float(threshold)
        normed = _l2_normalize_rows(embeddings)

        with self._lock:
            if len(self._person_names) == 0:
                return []

            best_per_person: Dict[str, float] = {}
            for q in normed:
                scores = self._compute_all_person_scores(q)
                for pid, sim in scores.items():
                    name = self._person_names.get(pid, "")
                    if exclude_name and name.lower() == exclude_name.strip().lower():
                        continue
                    if sim > best_per_person.get(pid, -1.0):
                        best_per_person[pid] = sim

            conflicts = [
                ConflictInfo(person_id=pid, name=self._person_names[pid], similarity=sim)
                for pid, sim in best_per_person.items()
                if sim >= thresh
            ]
            conflicts.sort(key=lambda c: c.similarity, reverse=True)
            return conflicts

    def register_person(
        self,
        name: str,
        embeddings: np.ndarray,
        angle_tags: Optional[Sequence[str]] = None,
        quality_scores: Optional[Sequence[float]] = None,
        append_if_exists: bool = True,
    ) -> PersonSummary:
        """Register a person (or append embeddings if name exists) without saving raw images."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Person name must not be empty.")

        normed = _l2_normalize_rows(embeddings)
        if len(normed) == 0:
            raise ValueError("At least one embedding is required for registration.")
        if normed.shape[1] != self.embedding_dim:
            raise ValueError(f"Expected {self.embedding_dim}-D embeddings, got {normed.shape[1]}-D.")

        tags = list(angle_tags) if angle_tags is not None else ["general"] * len(normed)
        quals = list(quality_scores) if quality_scores is not None else [1.0] * len(normed)
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._lock:
            existing = self._conn.execute(
                "SELECT person_id, name FROM persons WHERE LOWER(name) = LOWER(?)",
                (clean_name,),
            ).fetchone()

            if existing is not None:
                if not append_if_exists:
                    raise ValueError(f"Person {clean_name!r} already exists in the registry.")
                person_id = str(existing["person_id"])
            else:
                person_id = _slugify_id(clean_name)
                self._conn.execute(
                    "INSERT INTO persons (person_id, name, created_at, updated_at, sample_count) VALUES (?, ?, ?, ?, 0)",
                    (person_id, clean_name, now_iso, now_iso),
                )

            rows_to_insert = [
                (
                    person_id,
                    str(tags[i] if i < len(tags) else "general"),
                    float(quals[i] if i < len(quals) else 1.0),
                    vec.astype(np.float32).tobytes(),
                    now_iso,
                )
                for i, vec in enumerate(normed)
            ]
            self._conn.executemany(
                "INSERT INTO embeddings (person_id, angle_tag, quality_score, embedding, created_at) VALUES (?, ?, ?, ?, ?)",
                rows_to_insert,
            )
            self._recompute_person_centroid(person_id)
            self._conn.commit()
            self.rebuild_index()

            summary = self.get_person(person_id)
            assert summary is not None
            return summary

    def delete_person(self, identifier: str) -> bool:
        """Delete a person and all associated embeddings by person_id or exact name."""
        key = identifier.strip()
        if not key:
            return False
        with self._lock:
            row = self._conn.execute(
                "SELECT person_id FROM persons WHERE person_id = ? OR LOWER(name) = LOWER(?)",
                (key, key),
            ).fetchone()
            if row is None:
                return False
            self._conn.execute("DELETE FROM persons WHERE person_id = ?", (row["person_id"],))
            self._conn.commit()
            self.rebuild_index()
            return True

    def list_persons(self) -> List[PersonSummary]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT person_id, name, sample_count, created_at, updated_at FROM persons ORDER BY name ASC"
            ).fetchall()
            return [
                PersonSummary(
                    person_id=str(r["person_id"]),
                    name=str(r["name"]),
                    sample_count=int(r["sample_count"]),
                    created_at=str(r["created_at"]),
                    updated_at=str(r["updated_at"]),
                )
                for r in rows
            ]

    def get_person(self, identifier: str) -> Optional[PersonSummary]:
        key = identifier.strip()
        with self._lock:
            row = self._conn.execute(
                "SELECT person_id, name, sample_count, created_at, updated_at FROM persons "
                "WHERE person_id = ? OR LOWER(name) = LOWER(?)",
                (key, key),
            ).fetchone()
            if row is None:
                return None
            return PersonSummary(
                person_id=str(row["person_id"]),
                name=str(row["name"]),
                sample_count=int(row["sample_count"]),
                created_at=str(row["created_at"]),
                updated_at=str(row["updated_at"]),
            )

    def get_person_embeddings(self, identifier: str) -> np.ndarray:
        """Return all stored L2-normalized templates for a person."""
        with self._lock:
            p = self.get_person(identifier)
            if p is None:
                return np.zeros((0, self.embedding_dim), dtype=np.float32)
            rows = self._conn.execute(
                "SELECT embedding FROM embeddings WHERE person_id = ? ORDER BY id ASC",
                (p.person_id,),
            ).fetchall()
            if not rows:
                return np.zeros((0, self.embedding_dim), dtype=np.float32)
            return np.stack([np.frombuffer(r["embedding"], dtype=np.float32).copy() for r in rows], axis=0)

    def _compute_all_person_scores(self, query_vec: np.ndarray) -> Dict[str, float]:
        """Compute consensus cosine similarity (0.85 * best_template + 0.15 * centroid) per person."""
        centroid_scores: Dict[str, float] = {}
        template_scores: Dict[str, float] = {}
        q = _l2_normalize_rows(query_vec)

        if self.use_faiss and self._faiss_centroid_index is not None and len(self._centroid_pids) > 0:
            k_c = len(self._centroid_pids)
            c_sims, c_idxs = self._faiss_centroid_index.search(q, k_c)
            for sim, idx in zip(c_sims[0], c_idxs[0]):
                if idx >= 0:
                    pid = self._centroid_pids[int(idx)]
                    fsim = float(sim)
                    if fsim > centroid_scores.get(pid, -2.0):
                        centroid_scores[pid] = fsim

            if self._faiss_template_index is not None and len(self._template_pids) > 0:
                k_t = min(len(self._template_pids), max(64, self._max_samples_per_person * 4))
                t_sims, t_idxs = self._faiss_template_index.search(q, k_t)
                for sim, idx in zip(t_sims[0], t_idxs[0]):
                    if idx >= 0:
                        pid = self._template_pids[int(idx)]
                        fsim = float(sim)
                        if fsim > template_scores.get(pid, -2.0):
                            template_scores[pid] = fsim
        else:
            # Normalized NumPy matrix fallback
            q1 = q[0]
            if len(self._centroid_matrix) > 0:
                c_sims = self._centroid_matrix @ q1
                for pid, sim in zip(self._centroid_pids, c_sims.tolist()):
                    if sim > centroid_scores.get(pid, -2.0):
                        centroid_scores[pid] = float(sim)

            if len(self._template_matrix) > 0:
                t_sims = self._template_matrix @ q1
                for pid, sim in zip(self._template_pids, t_sims.tolist()):
                    if sim > template_scores.get(pid, -2.0):
                        template_scores[pid] = float(sim)

        scores: Dict[str, float] = {}
        for pid in self._person_names:
            has_c = pid in centroid_scores
            has_t = pid in template_scores
            if has_t and has_c:
                scores[pid] = float(0.85 * template_scores[pid] + 0.15 * centroid_scores[pid])
            elif has_t:
                scores[pid] = template_scores[pid]
            elif has_c:
                scores[pid] = centroid_scores[pid]

        return scores

    def search_top_persons(self, query_embedding: np.ndarray) -> SearchScores:
        """Find the top-2 distinct enrolled persons by cosine similarity."""
        with self._lock:
            num_persons = len(self._person_names)
            if num_persons == 0:
                return SearchScores(
                    best_person_id=None,
                    best_name=None,
                    sim_1=0.0,
                    second_person_id=None,
                    second_name=None,
                    sim_2=0.0,
                    num_persons=0,
                )

            scores = self._compute_all_person_scores(query_embedding)
            if not scores:
                return SearchScores(None, None, 0.0, None, None, 0.0, num_persons)

            ranked: List[Tuple[str, float]] = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            best_pid, sim_1 = ranked[0]
            best_name = self._person_names.get(best_pid)

            if len(ranked) >= 2:
                second_pid, sim_2 = ranked[1]
                second_name = self._person_names.get(second_pid)
            else:
                second_pid, second_name, sim_2 = None, None, 0.0

            return SearchScores(
                best_person_id=best_pid,
                best_name=best_name,
                sim_1=float(sim_1),
                second_person_id=second_pid,
                second_name=second_name,
                sim_2=float(sim_2),
                num_persons=num_persons,
            )

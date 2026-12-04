"""Stage 4B — Dual-Check Cosine+Margin Matcher, Temporal Voting & Session Re-ID Memory."""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.config import IdentityConfig, MatcherConfig
from src.quality_gate import QualityResult
from src.registry import EmbeddingRegistry, SearchScores

logger = logging.getLogger(__name__)

STATE_LOCKED = "LOCKED"
STATE_VERIFYING = "VERIFYING"
STATE_UNKNOWN = "UNKNOWN"

MODALITY_FACE = "[FACE]"
MODALITY_REID = "[RE-ID]"
MODALITY_TRACK = "[TRACK]"
MODALITY_GATE = "[GATE]"


@dataclass
class SingleFrameMatch:
    """Single-frame result of the dual-check (similarity + margin) rule."""

    matched: bool
    person_id: Optional[str]
    name: Optional[str]
    sim_1: float
    sim_2: float
    margin: float
    num_persons: int


@dataclass
class TrackDecision:
    """Final per-track decision emitted on every frame for visualization & telemetry."""

    track_id: int
    state: str                   # STATE_LOCKED | STATE_VERIFYING | STATE_UNKNOWN
    person_id: Optional[str]
    label: str                   # Person name, "Verifying...", or "Unknown"
    confidence: float
    modality: str                # [FACE] | [RE-ID] | [TRACK] | [GATE]
    votes_for_label: int
    window_size: int
    quality: Optional[QualityResult] = None
    face_bbox: Optional[Tuple[int, int, int, int]] = None
    kps5: Optional[np.ndarray] = None
    state_changed: bool = False


@dataclass
class _TrackMemory:
    track_id: int
    vote_window: Deque[Tuple[Optional[str], Optional[str], float]]
    state: str = STATE_VERIFYING
    locked_person_id: Optional[str] = None
    locked_name: Optional[str] = None
    locked_confidence: float = 0.0
    locked_via_face: bool = False
    frontal_face_rejected_unknown: bool = False
    reverify_mismatch_streak: int = 0
    last_face_check_frame: int = -10_000_000
    last_reid_frame: int = -10_000_000
    last_seen_frame: int = 0
    cached_reid_embedding: Optional[np.ndarray] = None
    face_bbox: Optional[Tuple[int, int, int, int]] = None
    kps5: Optional[np.ndarray] = None
    last_modality: str = MODALITY_GATE


@dataclass
class _SessionReIDEntry:
    person_id: str
    name: str
    embedding: np.ndarray
    last_seen_ts: float


def _l2_norm(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(arr))
    return (arr / n).astype(np.float32) if n >= 1e-12 else arr


class IdentityMatcher:
    """Anti-false-positive matcher with dual-check gating, temporal hysteresis, and Re-ID memory."""

    def __init__(
        self,
        registry: EmbeddingRegistry,
        matcher_cfg: MatcherConfig,
        identity_cfg: Optional[IdentityConfig] = None,
    ) -> None:
        self.registry = registry
        self.cfg = matcher_cfg
        self.reverify_interval = identity_cfg.reverify_interval if identity_cfg is not None else 20

        self._lock = threading.RLock()
        self._tracks: Dict[int, _TrackMemory] = {}
        self._session_reid: Dict[str, _SessionReIDEntry] = {}

    def update_thresholds(
        self,
        face_threshold: Optional[float] = None,
        margin_delta: Optional[float] = None,
        reid_threshold: Optional[float] = None,
    ) -> None:
        """Thread-safe runtime update from dashboard calibration sliders."""
        with self._lock:
            changed = False
            if face_threshold is not None:
                self.cfg.face_threshold = float(np.clip(face_threshold, 0.0, 1.0))
                changed = True
            if margin_delta is not None:
                self.cfg.margin_delta = float(np.clip(margin_delta, 0.0, 1.0))
                changed = True
            if reid_threshold is not None:
                self.cfg.reid_threshold = float(np.clip(reid_threshold, 0.0, 1.0))
            if changed:
                for tm in self._tracks.values():
                    if not tm.locked_via_face:
                        tm.last_face_check_frame = -10_000_000

    def reset_unknown_tracks(self) -> None:
        """Promptly re-evaluate non-locked tracks after new identities are enrolled."""
        with self._lock:
            for tm in self._tracks.values():
                if not tm.locked_via_face:
                    tm.state = STATE_VERIFYING
                    tm.frontal_face_rejected_unknown = False
                    tm.vote_window.clear()
                    tm.last_face_check_frame = -10_000_000

    def invalidate_person(self, person_id: str) -> None:
        """Purge a deleted person from active tracks and short-term Re-ID memory."""
        with self._lock:
            self._session_reid.pop(person_id, None)
            for tm in self._tracks.values():
                if tm.locked_person_id == person_id:
                    tm.state = STATE_VERIFYING
                    tm.locked_person_id = None
                    tm.locked_name = None
                    tm.locked_confidence = 0.0
                    tm.locked_via_face = False
                    tm.reverify_mismatch_streak = 0
                    tm.vote_window.clear()
                    tm.last_face_check_frame = -10_000_000

    def reset_tracks(self) -> None:
        """Clear per-track temporal states (e.g. on video source switch)."""
        with self._lock:
            self._tracks.clear()
            self._session_reid.clear()

    def begin_frame(self, active_track_ids: Sequence[int], frame_idx: int, now_ts: Optional[float] = None) -> None:
        """Mark all tracks co-visible in the current frame and prune expired entries."""
        with self._lock:
            for tid in active_track_ids:
                self._get_or_create_track(tid, frame_idx)
        self.prune_stale_tracks(frame_idx, now_ts=now_ts)

    def _co_visible_claimed_pids(
        self,
        exclude_track_id: int,
        frame_idx: int,
        face_only: bool = False,
    ) -> Dict[str, Tuple[int, float, int]]:
        """Return person_ids currently locked on other tracks in the same frame."""
        claimed: Dict[str, Tuple[int, float, int]] = {}
        for tid, other in self._tracks.items():
            if tid == exclude_track_id or other.last_seen_frame != frame_idx:
                continue
            if other.state != STATE_LOCKED or other.locked_person_id is None:
                continue
            if face_only and not other.locked_via_face:
                continue
            pid = other.locked_person_id
            rank = (1 if other.locked_via_face else 0, float(other.locked_confidence), -tid)
            if pid not in claimed or rank > claimed[pid]:
                claimed[pid] = rank
        return claimed

    def _get_or_create_track(self, track_id: int, frame_idx: int) -> _TrackMemory:
        tm = self._tracks.get(track_id)
        if tm is None:
            tm = _TrackMemory(
                track_id=track_id,
                vote_window=deque(maxlen=self.cfg.voting_window),
                last_seen_frame=frame_idx,
            )
            self._tracks[track_id] = tm
        else:
            tm.last_seen_frame = frame_idx
        return tm

    def prune_stale_tracks(self, current_frame_idx: int, now_ts: Optional[float] = None) -> None:
        """Garbage-collect disappeared tracks and expired session Re-ID entries."""
        ts = time.time() if now_ts is None else now_ts
        with self._lock:
            stale_ids = [
                tid
                for tid, tm in self._tracks.items()
                if (current_frame_idx - tm.last_seen_frame) > self.cfg.track_stale_frames
            ]
            for tid in stale_ids:
                del self._tracks[tid]

            expired_pids = [
                pid
                for pid, entry in self._session_reid.items()
                if (ts - entry.last_seen_ts) > self.cfg.session_reid_ttl_sec
            ]
            for pid in expired_pids:
                del self._session_reid[pid]

    def match_face_once(
        self,
        face_embedding: np.ndarray,
        face_threshold: Optional[float] = None,
        margin_delta: Optional[float] = None,
    ) -> SingleFrameMatch:
        """Apply Dual-Check rule: sim_1 >= face_threshold AND (sim_1 - sim_2) >= margin_delta."""
        scores: SearchScores = self.registry.search_top_persons(face_embedding)
        f_thresh = self.cfg.face_threshold if face_threshold is None else float(face_threshold)
        m_delta = self.cfg.margin_delta if margin_delta is None else float(margin_delta)

        if scores.best_person_id is None:
            return SingleFrameMatch(False, None, None, 0.0, 0.0, 0.0, scores.num_persons)

        margin_ok = True if scores.num_persons == 1 else (scores.margin >= m_delta)
        sim_ok = scores.sim_1 >= f_thresh
        matched = bool(sim_ok and margin_ok)

        return SingleFrameMatch(
            matched=matched,
            person_id=scores.best_person_id if matched else None,
            name=scores.best_name if matched else None,
            sim_1=scores.sim_1,
            sim_2=scores.sim_2,
            margin=scores.margin,
            num_persons=scores.num_persons,
        )

    def should_run_face(self, track_id: int, frame_idx: int) -> bool:
        """Decoupled scheduler: immediate on verifying tracks, periodic on locked/unknown tracks."""
        with self._lock:
            tm = self._get_or_create_track(track_id, frame_idx)
            if tm.locked_via_face:
                if tm.reverify_mismatch_streak > 0:
                    return True
                return (frame_idx - tm.last_face_check_frame) >= self.reverify_interval
            if tm.state == STATE_UNKNOWN:
                return (frame_idx - tm.last_face_check_frame) >= max(5, self.reverify_interval // 2)
            return True

    def should_run_reid(self, track_id: int, frame_idx: int, quality_passed: bool) -> bool:
        """Determine whether to run OSNet Body Re-ID for caching or fallback recovery."""
        with self._lock:
            tm = self._get_or_create_track(track_id, frame_idx)
            if tm.locked_via_face and tm.locked_person_id is not None:
                # Cache live body appearance immediately on lock, and refresh periodically when quality is clean
                if tm.cached_reid_embedding is None:
                    return True
                return quality_passed and (frame_idx - tm.last_reid_frame) >= self.reverify_interval

            # Track is not face-locked: allow Re-ID fallback only if session memory has
            # an identity not already co-visible on another track in this frame
            if not self._session_reid or tm.frontal_face_rejected_unknown:
                return False
            claimed = self._co_visible_claimed_pids(track_id, frame_idx)
            if not any(pid not in claimed for pid in self._session_reid):
                return False
            if tm.state == STATE_LOCKED and (frame_idx - tm.last_reid_frame) < max(5, self.reverify_interval // 2):
                return False
            if not quality_passed or tm.last_face_check_frame < 0:
                return (frame_idx - tm.last_reid_frame) >= 5
            return False

    def submit_face_observation(
        self,
        track_id: int,
        frame_idx: int,
        face_embedding: np.ndarray,
        quality: Optional[QualityResult] = None,
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
        kps5: Optional[np.ndarray] = None,
        now_ts: Optional[float] = None,
    ) -> TrackDecision:
        """Evaluate face embedding with Dual-Check and update sliding-window temporal voting."""
        ts = time.time() if now_ts is None else now_ts
        with self._lock:
            tm = self._get_or_create_track(track_id, frame_idx)
            prev_state = tm.state
            prev_pid = tm.locked_person_id

            tm.last_face_check_frame = frame_idx
            if face_bbox is not None:
                tm.face_bbox = face_bbox
            if kps5 is not None:
                tm.kps5 = kps5

            match = self.match_face_once(face_embedding)
            vote_pid = match.person_id
            vote_name = match.name
            if match.matched and vote_pid is not None:
                claimed_face = self._co_visible_claimed_pids(track_id, frame_idx, face_only=True)
                if vote_pid in claimed_face and claimed_face[vote_pid][1] >= (match.sim_1 + 0.02):
                    # Another co-visible track in this frame holds this identity with higher face similarity
                    vote_pid = None
                    vote_name = None

            tm.vote_window.append((vote_pid, vote_name, match.sim_1))

            # Tally sliding window votes
            pid_counts: Counter = Counter()
            pid_sims: Dict[str, List[float]] = {}
            pid_names: Dict[str, str] = {}
            unknown_votes = 0

            for pid, pname, sim in tm.vote_window:
                if pid is None:
                    unknown_votes += 1
                else:
                    pid_counts[pid] += 1
                    pid_sims.setdefault(pid, []).append(sim)
                    if pname:
                        pid_names[pid] = pname

            top_pid: Optional[str] = None
            top_votes = 0
            top_mean_sim = 0.0
            if pid_counts:
                top_pid, top_votes = pid_counts.most_common(1)[0]
                top_mean_sim = float(np.mean(pid_sims[top_pid]))

            if not tm.locked_via_face:
                if top_pid is not None and top_votes >= self.cfg.min_votes_to_lock:
                    tm.state = STATE_LOCKED
                    tm.locked_person_id = top_pid
                    tm.locked_name = pid_names.get(top_pid, top_pid)
                    tm.locked_confidence = top_mean_sim
                    tm.locked_via_face = True
                    tm.frontal_face_rejected_unknown = False
                    tm.last_modality = MODALITY_FACE

                    # Seed session Re-ID immediately if we already extracted a body crop
                    if tm.cached_reid_embedding is not None:
                        self._upsert_session_reid(top_pid, tm.locked_name, tm.cached_reid_embedding, ts)
                else:
                    # Immediately revoke temporary Re-ID bridge if frontal face rejects
                    if tm.locked_person_id is not None and not tm.locked_via_face and unknown_votes >= 1:
                        tm.locked_person_id = None
                        tm.locked_name = None
                        tm.locked_confidence = 0.0

                    if unknown_votes >= self.cfg.min_votes_to_lock:
                        tm.state = STATE_UNKNOWN
                        tm.locked_person_id = None
                        tm.locked_name = "Unknown"
                        tm.locked_confidence = match.sim_1
                        tm.frontal_face_rejected_unknown = True
                        tm.last_modality = MODALITY_FACE
                    elif tm.locked_person_id is not None:
                        # Temporarily keep Re-ID bridge while accumulating face votes
                        tm.state = STATE_LOCKED
                        tm.last_modality = MODALITY_REID
                    else:
                        tm.state = STATE_VERIFYING
                        tm.locked_confidence = match.sim_1
                        tm.last_modality = MODALITY_FACE
            else:
                # Already face-locked: enforce hysteresis, accelerate re-check on mismatch,
                # and revoke stale lock if sustained clean frontal checks reject the locked person
                if match.matched and vote_pid == tm.locked_person_id:
                    tm.reverify_mismatch_streak = 0
                    tm.locked_confidence = float(0.6 * tm.locked_confidence + 0.4 * match.sim_1)
                    tm.frontal_face_rejected_unknown = False
                    tm.state = STATE_LOCKED
                    tm.last_modality = MODALITY_FACE
                else:
                    tm.reverify_mismatch_streak += 1
                    if (
                        top_pid is not None
                        and top_pid != tm.locked_person_id
                        and top_votes >= self.cfg.overwrite_min_votes
                        and top_mean_sim >= self.cfg.overwrite_min_similarity
                    ):
                        logger.info(
                            "Track %d identity overwrite: %s -> %s (votes=%d/%d, sim=%.3f)",
                            track_id,
                            tm.locked_name,
                            pid_names.get(top_pid, top_pid),
                            top_votes,
                            len(tm.vote_window),
                            top_mean_sim,
                        )
                        tm.locked_person_id = top_pid
                        tm.locked_name = pid_names.get(top_pid, top_pid)
                        tm.locked_confidence = top_mean_sim
                        tm.frontal_face_rejected_unknown = False
                        tm.reverify_mismatch_streak = 0
                        tm.state = STATE_LOCKED
                        tm.last_modality = MODALITY_FACE
                    elif tm.reverify_mismatch_streak >= self.cfg.overwrite_min_votes:
                        logger.info(
                            "Track %d identity revoked from %s after %d consecutive mismatches",
                            track_id,
                            tm.locked_name,
                            tm.reverify_mismatch_streak,
                        )
                        tm.locked_via_face = False
                        tm.locked_person_id = None
                        tm.reverify_mismatch_streak = 0
                        if top_pid is not None and top_pid != prev_pid and top_votes >= self.cfg.min_votes_to_lock:
                            tm.state = STATE_LOCKED
                            tm.locked_person_id = top_pid
                            tm.locked_name = pid_names.get(top_pid, top_pid)
                            tm.locked_confidence = top_mean_sim
                            tm.locked_via_face = True
                            tm.frontal_face_rejected_unknown = False
                            tm.last_modality = MODALITY_FACE
                        elif unknown_votes >= self.cfg.min_votes_to_lock:
                            tm.state = STATE_UNKNOWN
                            tm.locked_name = "Unknown"
                            tm.locked_confidence = match.sim_1
                            tm.frontal_face_rejected_unknown = True
                            tm.last_modality = MODALITY_FACE
                        else:
                            tm.state = STATE_VERIFYING
                            tm.locked_name = None
                            tm.locked_confidence = match.sim_1
                            tm.last_modality = MODALITY_FACE
                    else:
                        tm.state = STATE_LOCKED
                        tm.last_modality = MODALITY_FACE

                if tm.state == STATE_LOCKED and tm.locked_person_id is not None and tm.locked_person_id in self._session_reid:
                    self._session_reid[tm.locked_person_id].last_seen_ts = ts

            votes_shown = top_votes if tm.locked_person_id == top_pid else pid_counts.get(tm.locked_person_id or "", 0)
            state_changed = (tm.state != prev_state) or (tm.locked_person_id != prev_pid)
            return self._build_decision(tm, quality=quality, votes_for_label=votes_shown, state_changed=state_changed)

    def submit_body_reid(
        self,
        track_id: int,
        frame_idx: int,
        body_embedding: np.ndarray,
        quality: Optional[QualityResult] = None,
        now_ts: Optional[float] = None,
    ) -> Optional[TrackDecision]:
        """Cache live body template for face-locked tracks OR recover turned-away tracks from session memory."""
        ts = time.time() if now_ts is None else now_ts
        norm_emb = _l2_norm(body_embedding)

        with self._lock:
            tm = self._get_or_create_track(track_id, frame_idx)
            tm.last_reid_frame = frame_idx
            tm.cached_reid_embedding = norm_emb

            if tm.locked_via_face and tm.locked_person_id is not None:
                self._upsert_session_reid(
                    tm.locked_person_id,
                    tm.locked_name or tm.locked_person_id,
                    norm_emb,
                    ts,
                )
                return None

            if tm.frontal_face_rejected_unknown or not self._session_reid:
                return None

            # Search short-term session Re-ID memory excluding identities already locked on co-visible tracks
            claimed = self._co_visible_claimed_pids(track_id, frame_idx)
            scores: List[Tuple[str, str, float]] = []
            for pid, entry in self._session_reid.items():
                if pid in claimed:
                    continue
                if (ts - entry.last_seen_ts) > self.cfg.session_reid_ttl_sec:
                    continue
                sim = float(np.dot(norm_emb, entry.embedding))
                scores.append((pid, entry.name, sim))

            if not scores:
                return None

            scores.sort(key=lambda x: x[2], reverse=True)
            best_pid, best_name, sim_1 = scores[0]
            sim_2 = scores[1][2] if len(scores) >= 2 else 0.0
            margin_ok = True if len(scores) == 1 else ((sim_1 - sim_2) >= self.cfg.reid_margin_delta)

            if sim_1 >= self.cfg.reid_threshold and margin_ok:
                prev_state = tm.state
                prev_pid = tm.locked_person_id
                tm.state = STATE_LOCKED
                tm.locked_person_id = best_pid
                tm.locked_name = best_name
                tm.locked_confidence = sim_1
                tm.last_modality = MODALITY_REID
                state_changed = (tm.state != prev_state) or (tm.locked_person_id != prev_pid)
                return self._build_decision(tm, quality=quality, votes_for_label=0, state_changed=state_changed)

            return None

    def resolve_frame_conflicts(
        self,
        active_track_ids: Sequence[int],
        frame_idx: int,
        decisions: Dict[int, TrackDecision],
    ) -> Dict[int, TrackDecision]:
        """Enforce 1-to-1 identity uniqueness across co-visible tracks in the same frame."""
        with self._lock:
            by_pid: Dict[str, List[int]] = {}
            for tid in active_track_ids:
                dec = decisions.get(tid)
                tm = self._tracks.get(tid)
                if dec is None or tm is None:
                    continue
                if dec.state == STATE_LOCKED and dec.person_id is not None:
                    by_pid.setdefault(dec.person_id, []).append(tid)

            for pid, competing_tids in by_pid.items():
                if len(competing_tids) < 2:
                    continue

                def _priority(tid: int) -> Tuple[int, float, int, int]:
                    tm = self._tracks[tid]
                    return (
                        1 if tm.locked_via_face else 0,
                        float(tm.locked_confidence),
                        decisions[tid].votes_for_label,
                        -tid,
                    )

                ranked_tids = sorted(competing_tids, key=_priority, reverse=True)
                for loser_tid in ranked_tids[1:]:
                    loser = self._tracks[loser_tid]
                    cleaned = deque(
                        [
                            (None, None, sim) if p == pid else (p, n, sim)
                            for p, n, sim in loser.vote_window
                        ],
                        maxlen=self.cfg.voting_window,
                    )
                    loser.vote_window = cleaned
                    unknown_votes = sum(1 for p, _, _ in loser.vote_window if p is None)
                    loser.locked_person_id = None
                    loser.locked_confidence = 0.0
                    loser.locked_via_face = False
                    loser.reverify_mismatch_streak = 0
                    loser.last_face_check_frame = -10_000_000
                    if loser.frontal_face_rejected_unknown or unknown_votes >= self.cfg.min_votes_to_lock:
                        loser.state = STATE_UNKNOWN
                        loser.locked_name = "Unknown"
                        loser.frontal_face_rejected_unknown = True
                        loser.last_modality = MODALITY_FACE
                    else:
                        loser.state = STATE_VERIFYING
                        loser.locked_name = None
                        loser.last_modality = MODALITY_GATE

                    decisions[loser_tid] = self._build_decision(
                        loser,
                        quality=decisions[loser_tid].quality,
                        votes_for_label=0,
                        state_changed=True,
                    )
            return decisions

    def get_track_decision(
        self,
        track_id: int,
        frame_idx: int,
        quality: Optional[QualityResult] = None,
        modality_override: Optional[str] = None,
    ) -> TrackDecision:
        """Return current persistent track state when ArcFace is skipped (tracking / quality-gated frames)."""
        with self._lock:
            tm = self._get_or_create_track(track_id, frame_idx)
            if modality_override is not None:
                modality = modality_override
            elif tm.state == STATE_LOCKED:
                modality = MODALITY_REID if (not tm.locked_via_face and tm.last_modality == MODALITY_REID) else MODALITY_TRACK
            else:
                modality = MODALITY_GATE

            if tm.state == STATE_LOCKED and tm.locked_person_id in self._session_reid:
                self._session_reid[tm.locked_person_id].last_seen_ts = time.time()

            votes = sum(1 for pid, _, _ in tm.vote_window if pid == tm.locked_person_id and pid is not None)
            return self._build_decision(tm, quality=quality, votes_for_label=votes, state_changed=False, modality_override=modality)

    def _upsert_session_reid(self, person_id: str, name: str, emb: np.ndarray, ts: float) -> None:
        existing = self._session_reid.get(person_id)
        if existing is None:
            self._session_reid[person_id] = _SessionReIDEntry(
                person_id=person_id,
                name=name,
                embedding=emb,
                last_seen_ts=ts,
            )
        else:
            alpha = self.cfg.session_reid_ema_alpha
            blended = _l2_norm((1.0 - alpha) * existing.embedding + alpha * emb)
            existing.embedding = blended
            existing.name = name
            existing.last_seen_ts = ts

    def _build_decision(
        self,
        tm: _TrackMemory,
        quality: Optional[QualityResult],
        votes_for_label: int,
        state_changed: bool,
        modality_override: Optional[str] = None,
    ) -> TrackDecision:
        if tm.state == STATE_LOCKED and tm.locked_name:
            label = tm.locked_name
        elif tm.state == STATE_UNKNOWN:
            label = "Unknown"
        else:
            label = "Verifying..."

        return TrackDecision(
            track_id=tm.track_id,
            state=tm.state,
            person_id=tm.locked_person_id,
            label=label,
            confidence=float(tm.locked_confidence),
            modality=modality_override or tm.last_modality,
            votes_for_label=votes_for_label,
            window_size=len(tm.vote_window),
            quality=quality,
            face_bbox=tm.face_bbox,
            kps5=tm.kps5,
            state_changed=state_changed,
        )

"""Unit and integration tests for PoseID (runs full suite when ML deps are installed)."""

from __future__ import annotations

import collections
import tempfile
import threading
import unittest
from pathlib import Path

try:
    import cv2  # noqa: F401
    import numpy as np
    import yaml  # noqa: F401
    from pydantic import BaseModel  # noqa: F401
    _DEPS_AVAILABLE = True
except ImportError:
    _DEPS_AVAILABLE = False


@unittest.skipUnless(_DEPS_AVAILABLE, "Requires numpy, opencv-python, pyyaml, and pydantic from requirements.txt")
class TestPoseIDCore(unittest.TestCase):
    def test_config_loads_defaults_and_yaml(self) -> None:
        from src.config import load_config

        cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
        self.assertEqual(cfg.perception.pose_model, "yolo11s-pose.pt")
        self.assertEqual(cfg.perception.tracker_config, "botsort.yaml")
        self.assertEqual(cfg.quality_gate.min_face_width, 64)
        self.assertEqual(cfg.identity.reverify_interval, 20)
        self.assertAlmostEqual(cfg.matcher.face_threshold, 0.55)
        self.assertAlmostEqual(cfg.matcher.margin_delta, 0.08)
        self.assertEqual(cfg.matcher.voting_window, 5)
        self.assertEqual(cfg.matcher.min_votes_to_lock, 3)

    def test_quality_gate_yaw_blur_and_resolution(self) -> None:
        from src.config import QualityGateConfig
        from src.quality_gate import QualityGate, estimate_yaw_and_frontality

        # Frontal keypoints -> low yaw, high frontality
        yaw_f, front_f, issue_f = estimate_yaw_and_frontality(
            nose=np.array([150.0, 110.0]),
            left_eye=np.array([170.0, 95.0]),
            right_eye=np.array([130.0, 95.0]),
            left_ear=np.array([195.0, 105.0]),
            right_ear=np.array([105.0, 105.0]),
        )
        self.assertIsNone(issue_f)
        self.assertLess(yaw_f, 5.0)
        self.assertGreater(front_f, 0.9)

        # Extreme side profile -> high yaw, low frontality
        yaw_s, front_s, _ = estimate_yaw_and_frontality(
            nose=np.array([185.0, 110.0]),
            left_eye=np.array([170.0, 95.0]),
            right_eye=np.array([130.0, 95.0]),
        )
        self.assertGreater(yaw_s, 45.0)
        self.assertLess(front_s, 0.35)

        # Sharp vs blurry synthetic frame check
        gate = QualityGate(QualityGateConfig())
        sharp_img = np.zeros((480, 640, 3), dtype=np.uint8)
        # Checkerboard texture inside face ROI gives high Laplacian variance
        for y in range(60, 240, 4):
            for x in range(220, 420, 4):
                if ((x + y) // 4) % 2 == 0:
                    sharp_img[y:y + 4, x:x + 4] = 255

        kps = np.zeros((17, 3), dtype=np.float32)
        kps[0] = [320, 145, 0.95]  # nose
        kps[1] = [348, 120, 0.95]  # left eye
        kps[2] = [292, 120, 0.95]  # right eye
        kps[3] = [378, 130, 0.95]  # left ear
        kps[4] = [262, 130, 0.95]  # right ear
        bbox = np.array([200, 60, 440, 450], dtype=np.float32)

        res_sharp = gate.evaluate(sharp_img, bbox, kps)
        self.assertTrue(res_sharp.passed, msg=f"Expected pass, got {res_sharp.rejection_reason}")
        self.assertGreaterEqual(res_sharp.face_width, 64)
        self.assertGreaterEqual(res_sharp.face_height, 64)

        blurry_img = np.full((480, 640, 3), 128, dtype=np.uint8)
        res_blur = gate.evaluate(blurry_img, bbox, kps)
        self.assertFalse(res_blur.passed)
        self.assertEqual(res_blur.rejection_reason, "blurry")

    def test_registry_dual_check_voting_and_reid(self) -> None:
        from src.config import IdentityConfig, MatcherConfig, RegistryConfig
        from src.matcher import (
            MODALITY_FACE,
            MODALITY_REID,
            MODALITY_TRACK,
            STATE_LOCKED,
            STATE_UNKNOWN,
            STATE_VERIFYING,
            IdentityMatcher,
        )
        from src.registry import EmbeddingRegistry

        rng = np.random.default_rng(7)
        alice_base = rng.standard_normal(512).astype(np.float32)
        alice_base /= np.linalg.norm(alice_base)
        bob_base = rng.standard_normal(512).astype(np.float32)
        bob_base -= np.dot(bob_base, alice_base) * alice_base
        bob_base /= np.linalg.norm(bob_base)
        stranger = rng.standard_normal(512).astype(np.float32)
        stranger -= np.dot(stranger, alice_base) * alice_base
        stranger -= np.dot(stranger, bob_base) * bob_base
        stranger /= np.linalg.norm(stranger)

        with tempfile.TemporaryDirectory() as tmp:
            reg_cfg = RegistryConfig(
                db_path=str(Path(tmp) / "poseid.db"),
                index_path=str(Path(tmp) / "emb.faiss"),
                use_faiss=True,
                conflict_threshold=0.65,
            )
            reg = EmbeddingRegistry(reg_cfg)
            alice = reg.register_person("Alice", np.stack([alice_base, alice_base], axis=0))
            reg.register_person("Bob", bob_base[np.newaxis, :])

            # Conflict check warns on near-duplicate of Alice
            conflicts = reg.check_conflicts(alice_base[np.newaxis, :], exclude_name="NewPerson")
            self.assertEqual(len(conflicts), 1)
            self.assertEqual(conflicts[0].name, "Alice")

            # Matcher dual-check & temporal voting (3/5)
            matcher = IdentityMatcher(reg, MatcherConfig(), IdentityConfig(reverify_interval=20))

            # Ambiguous blend between Alice and Bob must fail margin check!
            ambig = alice_base + bob_base
            ambig /= np.linalg.norm(ambig)
            m_ambig = matcher.match_face_once(ambig)
            self.assertFalse(m_ambig.matched)

            # Frame 0..1: Verifying
            d0 = matcher.submit_face_observation(1, 0, alice_base)
            self.assertEqual(d0.state, STATE_VERIFYING)
            d1 = matcher.submit_face_observation(1, 1, alice_base)
            self.assertEqual(d1.state, STATE_VERIFYING)
            # Frame 2: 3rd consistent vote locks Alice
            d2 = matcher.submit_face_observation(1, 2, alice_base)
            self.assertEqual(d2.state, STATE_LOCKED)
            self.assertEqual(d2.label, "Alice")
            self.assertEqual(d2.modality, MODALITY_FACE)

            # Decoupled scheduler skips ArcFace for frames 3..21
            self.assertFalse(matcher.should_run_face(1, 3))
            self.assertFalse(matcher.should_run_face(1, 21))
            self.assertTrue(matcher.should_run_face(1, 22))
            d_trk = matcher.get_track_decision(1, 10)
            self.assertEqual(d_trk.modality, MODALITY_TRACK)

            # Cache Alice's body Re-ID vector
            body_alice = rng.standard_normal(512).astype(np.float32)
            body_alice /= np.linalg.norm(body_alice)
            matcher.submit_body_reid(1, 10, body_alice)

            # New track #2 enters turned away -> Body Re-ID recovers Alice!
            self.assertTrue(matcher.should_run_reid(2, 15, quality_passed=False))
            d_reid = matcher.submit_body_reid(2, 15, body_alice)
            self.assertIsNotNone(d_reid)
            assert d_reid is not None
            self.assertEqual(d_reid.label, "Alice")
            self.assertEqual(d_reid.modality, MODALITY_REID)

            # Stranger track #3 fails frontal face checks -> locked as UNKNOWN, immune to Re-ID override
            for f in range(3):
                d_s = matcher.submit_face_observation(3, 20 + f, stranger)
            self.assertEqual(d_s.state, STATE_UNKNOWN)
            self.assertFalse(matcher.should_run_reid(3, 25, quality_passed=False))
            self.assertIsNone(matcher.submit_body_reid(3, 25, body_alice))

            # Registry delete invalidates Alice
            self.assertTrue(reg.delete_person(alice.person_id))
            matcher.invalidate_person(alice.person_id)
            self.assertEqual(matcher.get_track_decision(1, 30).state, STATE_VERIFYING)
            reg.close()

    def test_evaluation_threshold_sweep(self) -> None:
        from evaluate import ProbeSample, evaluate_threshold_sweep
        from src.registry import SearchScores

        probes = [
            ProbeSample("g1", "Alice", True, SearchScores("p1", "Alice", 0.72, "p2", "Bob", 0.25, 2)),
            ProbeSample("g2", "Alice", True, SearchScores("p1", "Alice", 0.58, "p2", "Bob", 0.30, 2)),
            ProbeSample("i1", "Unknown", False, SearchScores("p1", "Alice", 0.48, "p2", "Bob", 0.20, 2)),
            ProbeSample("i2", "Unknown", False, SearchScores("p1", "Bob", 0.31, "p2", "Alice", 0.15, 2)),
        ]
        sweep = evaluate_threshold_sweep(probes, thresholds=[0.40, 0.55, 0.70], margin_delta=0.08)
        self.assertEqual(len(sweep), 3)
        # At 0.40, i1 (0.48) is falsely accepted -> FAR > 0
        self.assertGreater(sweep[0].far, 0.0)
        # At 0.55, all 4 probes classified accurately -> FAR == 0, FRR == 0, Acc == 1.0
        self.assertEqual(sweep[1].far, 0.0)
        self.assertEqual(sweep[1].frr, 0.0)
        self.assertAlmostEqual(sweep[1].accuracy, 1.0)
        # At 0.70, g2 (0.58) is falsely rejected -> FRR == 0.5
        self.assertAlmostEqual(sweep[2].frr, 0.5)

    def test_covisible_multi_person_uniqueness_and_reid_isolation(self) -> None:
        from src.config import IdentityConfig, MatcherConfig, RegistryConfig
        from src.matcher import STATE_LOCKED, STATE_UNKNOWN, IdentityMatcher
        from src.registry import EmbeddingRegistry

        rng = np.random.default_rng(42)
        saish_vec = rng.standard_normal(512).astype(np.float32)
        saish_vec /= np.linalg.norm(saish_vec)
        other_vec = rng.standard_normal(512).astype(np.float32)
        other_vec -= np.dot(other_vec, saish_vec) * saish_vec
        other_vec /= np.linalg.norm(other_vec)

        # Lookalike sibling vector that still scores ~0.68 cosine similarity against Saish
        lookalike = 0.68 * saish_vec + float(np.sqrt(1.0 - 0.68 ** 2)) * other_vec
        lookalike /= np.linalg.norm(lookalike)
        body_vec = rng.standard_normal(512).astype(np.float32)
        body_vec /= np.linalg.norm(body_vec)

        with tempfile.TemporaryDirectory() as tmp:
            reg = EmbeddingRegistry(RegistryConfig(db_path=str(Path(tmp) / "p.db"), index_path=str(Path(tmp) / "e.faiss")))
            saish = reg.register_person("Saish", np.stack([saish_vec, saish_vec], axis=0))
            matcher = IdentityMatcher(reg, MatcherConfig(), IdentityConfig(reverify_interval=20))

            # Frame 0..2: Track 1 locks Saish cleanly (sim ~ 1.0) and caches body Re-ID
            for f in range(3):
                matcher.begin_frame([1], f)
                d1 = matcher.submit_face_observation(1, f, saish_vec)
            self.assertEqual(d1.state, STATE_LOCKED)
            self.assertEqual(d1.label, "Saish")
            matcher.submit_body_reid(1, 2, body_vec)

            # Frame 5: Track 1 and Track 2 are BOTH in the frame; Track 2 has identical body vector
            matcher.begin_frame([1, 2], 5)
            self.assertFalse(matcher.should_run_reid(2, 5, quality_passed=False))
            self.assertIsNone(matcher.submit_body_reid(2, 5, body_vec))

            # Track 2 submits lookalike face (~0.68 < 1.0) while Track 1 is co-visible holding Saish
            for f in range(6, 9):
                matcher.begin_frame([1, 2], f)
                d2 = matcher.submit_face_observation(2, f, lookalike)
            self.assertEqual(d2.state, STATE_UNKNOWN)
            self.assertNotEqual(d2.label, "Saish")

            # Simultaneous conflict resolution must guarantee <= 1 locked track per person_id
            matcher._tracks[4] = matcher._get_or_create_track(4, 10)
            matcher.begin_frame([1, 4], 10)
            for _ in range(3):
                matcher._tracks[4].vote_window.append((saish.person_id, "Saish", 0.62))
            matcher._tracks[4].state = STATE_LOCKED
            matcher._tracks[4].locked_person_id = saish.person_id
            matcher._tracks[4].locked_name = "Saish"
            matcher._tracks[4].locked_confidence = 0.62
            matcher._tracks[4].locked_via_face = True

            decisions = {
                1: matcher.get_track_decision(1, 10),
                4: matcher.get_track_decision(4, 10),
            }
            resolved = matcher.resolve_frame_conflicts([1, 4], 10, decisions)
            self.assertEqual(resolved[1].state, STATE_LOCKED)
            self.assertEqual(resolved[1].label, "Saish")
            self.assertNotEqual(resolved[4].state, STATE_LOCKED)

            # Once Track 1 exits frame (frame 20), Re-ID cleanly recovers Saish on solo Track 5
            matcher.begin_frame([5], 20)
            self.assertTrue(matcher.should_run_reid(5, 20, quality_passed=False))
            d5 = matcher.submit_body_reid(5, 20, body_vec)
            self.assertIsNotNone(d5)
            assert d5 is not None
            self.assertEqual(d5.label, "Saish")
            reg.close()

    def test_neighbor_face_rejected_by_expected_anchors(self) -> None:
        from types import SimpleNamespace
        from src.config import PoseIDConfig
        from src.identity_engine import IdentityEngine

        rng = np.random.default_rng(9)
        emb_neighbor = rng.standard_normal(512).astype(np.float32)
        emb_neighbor /= np.linalg.norm(emb_neighbor)
        emb_owner = rng.standard_normal(512).astype(np.float32)
        emb_owner /= np.linalg.norm(emb_owner)

        neighbor_face = SimpleNamespace(
            bbox=np.array([15.0, 35.0, 135.0, 185.0], dtype=np.float32),
            det_score=0.99,
            normed_embedding=emb_neighbor,
            kps=None,
        )
        owner_face = SimpleNamespace(
            bbox=np.array([175.0, 50.0, 265.0, 160.0], dtype=np.float32),
            det_score=0.78,
            normed_embedding=emb_owner,
            kps=None,
        )

        engine = IdentityEngine.__new__(IdentityEngine)
        engine.cfg = PoseIDConfig()
        engine.rec_model = None

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        anchors_p2 = [(220.0, 108.0), (235.0, 88.0), (205.0, 88.0)]

        # Case 1: Both faces inside crop -> must select smaller owned face matching anchors, never bigger neighbor
        engine.face_app = SimpleNamespace(get=lambda _img: [neighbor_face, owner_face])
        res = engine.extract_face_embedding(frame, head_crop_roi=(0, 0, 320, 240), quality_gate=None, expected_anchors=anchors_p2)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res.face_bbox, (175, 50, 265, 160))
        self.assertTrue(np.allclose(res.embedding, emb_owner, atol=1e-5))

        # Case 2: Only neighbor's face inside crop -> must return None (never assign neighbor's face)
        engine.face_app = SimpleNamespace(get=lambda _img: [neighbor_face])
        res_none = engine.extract_face_embedding(frame, head_crop_roi=(0, 0, 320, 240), quality_gate=None, expected_anchors=anchors_p2)
        self.assertIsNone(res_none)

    def test_pipeline_two_person_process_frame_never_clones_identity(self) -> None:
        from types import SimpleNamespace
        from src import PoseIDPipeline, STATE_LOCKED, STATE_UNKNOWN
        from src.config import PoseIDConfig
        from src.identity_engine import BodyReIDResult, FaceExtractionResult
        from src.perception import PerceptionResult, TrackedPerson
        from src.quality_gate import QualityGate
        from src.registry import EmbeddingRegistry

        rng = np.random.default_rng(123)
        saish_emb = rng.standard_normal(512).astype(np.float32)
        saish_emb /= np.linalg.norm(saish_emb)
        friend_emb = rng.standard_normal(512).astype(np.float32)
        friend_emb -= np.dot(friend_emb, saish_emb) * saish_emb
        friend_emb /= np.linalg.norm(friend_emb)
        shared_body_emb = rng.standard_normal(512).astype(np.float32)
        shared_body_emb /= np.linalg.norm(shared_body_emb)

        # Sharp synthetic frame with textured faces on left (Track 1) and right (Track 2)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for y in range(40, 240, 4):
            for x in range(40, 600, 4):
                if ((x + y) // 4) % 2 == 0:
                    frame[y:y + 4, x:x + 4] = 255

        def make_kps(cx: float, cy: float) -> np.ndarray:
            kps = np.zeros((17, 3), dtype=np.float32)
            kps[0] = [cx, cy + 15, 0.95]
            kps[1] = [cx + 22, cy - 8, 0.95]
            kps[2] = [cx - 22, cy - 8, 0.95]
            kps[3] = [cx + 46, cy + 2, 0.95]
            kps[4] = [cx - 46, cy + 2, 0.95]
            return kps

        # Put Track 2 (unenrolled friend) FIRST and Track 1 (Saish) SECOND to also test ordering
        t2 = TrackedPerson(track_id=2, bbox=np.array([340, 40, 580, 450], np.float32), confidence=0.92, keypoints=make_kps(460, 125))
        t1 = TrackedPerson(track_id=1, bbox=np.array([60, 40, 300, 450], np.float32), confidence=0.91, keypoints=make_kps(180, 125))

        class _FakePerception:
            device = "cpu"
            def process_frame(self, frame, frame_idx=0, timestamp=None, capture_ms=0.0):
                return PerceptionResult(frame=frame, frame_idx=frame_idx, timestamp=timestamp or 0.0, tracks=[t2, t1], pose_ms=1.0)

        class _FakeIdentityEngine:
            reid_backbone_name = "osnet_x1_0"
            def extract_face_embedding(self, frame, head_crop_roi=None, quality_gate=None, expected_anchors=None):
                acx = float(np.mean([p[0] for p in expected_anchors])) if expected_anchors else 0.0
                if acx < 320:
                    return FaceExtractionResult(embedding=saish_emb, face_bbox=(120, 70, 240, 210), kps5=np.zeros((5, 2), np.float32), det_score=0.95, face_ms=1.0)
                return FaceExtractionResult(embedding=friend_emb, face_bbox=(400, 70, 520, 210), kps5=np.zeros((5, 2), np.float32), det_score=0.95, face_ms=1.0)

            def extract_body_reid(self, frame, person_bbox):
                return BodyReIDResult(embedding=shared_body_emb, reid_ms=1.0, backbone="osnet_x1_0")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = PoseIDConfig()
            cfg.registry.db_path = str(Path(tmp) / "pipe.db")
            cfg.registry.index_path = str(Path(tmp) / "pipe.faiss")
            reg = EmbeddingRegistry(cfg.registry)
            reg.register_person("Saish", np.stack([saish_emb, saish_emb], axis=0))

            pipe = PoseIDPipeline(
                cfg=cfg,
                perception=_FakePerception(),
                quality_gate=QualityGate(cfg.quality_gate),
                identity_engine=_FakeIdentityEngine(),
                registry=reg,
            )

            step = None
            for f in range(4):
                step = pipe.process_frame(frame, frame_idx=f, timestamp=100.0 + f * 0.1)
            assert step is not None
            self.assertEqual(step.decisions[1].state, STATE_LOCKED)
            self.assertEqual(step.decisions[1].label, "Saish")
            self.assertEqual(step.decisions[2].state, STATE_UNKNOWN)
            self.assertEqual(step.decisions[2].label, "Unknown")
            reg.close()

    def test_locked_track_revokes_on_person_takeover(self) -> None:
        from src.config import IdentityConfig, MatcherConfig, RegistryConfig
        from src.matcher import STATE_LOCKED, STATE_UNKNOWN, IdentityMatcher
        from src.registry import EmbeddingRegistry

        rng = np.random.default_rng(77)
        alice = rng.standard_normal(512).astype(np.float32)
        alice /= np.linalg.norm(alice)
        bob = rng.standard_normal(512).astype(np.float32)
        bob -= np.dot(bob, alice) * alice
        bob /= np.linalg.norm(bob)
        stranger = rng.standard_normal(512).astype(np.float32)
        stranger -= np.dot(stranger, alice) * alice
        stranger -= np.dot(stranger, bob) * bob
        stranger /= np.linalg.norm(stranger)

        with tempfile.TemporaryDirectory() as tmp:
            reg = EmbeddingRegistry(RegistryConfig(db_path=str(Path(tmp) / "t.db"), index_path=str(Path(tmp) / "t.faiss")))
            reg.register_person("Alice", np.stack([alice, alice], axis=0))
            reg.register_person("Bob", np.stack([bob, bob], axis=0))
            matcher = IdentityMatcher(reg, MatcherConfig(), IdentityConfig(reverify_interval=20))

            # Lock Track 1 as Alice
            for f in range(3):
                matcher.begin_frame([1], f)
                d = matcher.submit_face_observation(1, f, alice)
            self.assertEqual(d.state, STATE_LOCKED)
            self.assertEqual(d.label, "Alice")

            # Stranger replaces Alice on same Track 1 at next reverify frame (22)
            # First mismatch triggers consecutive reverify (no 20-frame sleep!) and revokes after 4 mismatches
            matcher.begin_frame([1], 22)
            self.assertTrue(matcher.should_run_face(1, 22))
            matcher.submit_face_observation(1, 22, stranger)
            self.assertTrue(matcher.should_run_face(1, 23))  # Immediate accelerated reverify!
            for f in range(23, 26):
                matcher.begin_frame([1], f)
                d = matcher.submit_face_observation(1, f, stranger)
            self.assertEqual(d.state, STATE_UNKNOWN)
            self.assertEqual(d.label, "Unknown")

            # Lock Track 2 as Alice, then Bob steps into Track 2 -> must switch cleanly to Bob
            for f in range(30, 33):
                matcher.begin_frame([2], f)
                matcher.submit_face_observation(2, f, alice)
            matcher.begin_frame([2], 52)
            for f in range(52, 56):
                matcher.begin_frame([2], f)
                d_bob = matcher.submit_face_observation(2, f, bob)
            self.assertEqual(d_bob.state, STATE_LOCKED)
            self.assertEqual(d_bob.label, "Bob")
            reg.close()

    def test_count_clean_faces_in_frame_guard(self) -> None:
        from types import SimpleNamespace
        from src import PoseIDPipeline, PoseIDConfig
        from src.identity_engine import FaceExtractionResult
        from src.perception import TrackedPerson
        from src.quality_gate import QualityGate
        from src.registry import EmbeddingRegistry
        from web.server import PoseIDWebService

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        for y in range(40, 240, 4):
            for x in range(40, 600, 4):
                if ((x + y) // 4) % 2 == 0:
                    frame[y:y + 4, x:x + 4] = 255

        def make_kps(cx: float, cy: float) -> np.ndarray:
            kps = np.zeros((17, 3), dtype=np.float32)
            kps[0] = [cx, cy + 15, 0.95]
            kps[1] = [cx + 22, cy - 8, 0.95]
            kps[2] = [cx - 22, cy - 8, 0.95]
            return kps

        p1 = TrackedPerson(1, np.array([60, 40, 300, 450], np.float32), 0.9, make_kps(180, 125))
        p2 = TrackedPerson(2, np.array([340, 40, 580, 450], np.float32), 0.9, make_kps(460, 125))
        emb = np.ones(512, dtype=np.float32) / float(np.sqrt(512.0))

        svc = PoseIDWebService.__new__(PoseIDWebService)
        svc._infer_lock = threading.Lock()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PoseIDConfig()
            cfg.registry.db_path = str(Path(tmp) / "w.db")
            cfg.registry.index_path = str(Path(tmp) / "w.faiss")
            fake_perc = SimpleNamespace(detect_single=lambda _f: [p1, p2], device="cpu")
            fake_eng = SimpleNamespace(
                reid_backbone_name="osnet_x1_0",
                extract_face_embedding=lambda _f, head_crop_roi=None, quality_gate=None, expected_anchors=None: FaceExtractionResult(
                    emb,
                    (120, 70, 240, 210) if expected_anchors[0][0] < 320 else (400, 70, 520, 210),
                    np.zeros((5, 2), np.float32),
                    0.95,
                    1.0,
                ),
            )
            reg = EmbeddingRegistry(cfg.registry)
            svc.pipeline = PoseIDPipeline(
                cfg,
                perception=fake_perc,
                quality_gate=QualityGate(cfg.quality_gate),
                identity_engine=fake_eng,
                registry=reg,
            )
            self.assertEqual(svc.count_clean_faces_in_frame(frame), 2)
            reg.close()

    def test_upload_enrollment_lenient_mode_and_service_register(self) -> None:
        from types import SimpleNamespace
        import cv2
        from enroll import extract_clean_face_from_image
        from src import PoseIDConfig, PoseIDPipeline
        from src.identity_engine import IdentityEngine
        from src.quality_gate import QualityGate
        from src.registry import EmbeddingRegistry
        from web.server import PoseIDWebService

        # Moderately textured portrait face (~55 Laplacian var: softer than strict 85 video gate, sharper than 25 upload floor)
        soft_portrait = np.full((320, 320, 3), 120, dtype=np.uint8)
        for y in range(60, 260, 8):
            for x in range(60, 260, 8):
                if ((x + y) // 8) % 2 == 0:
                    soft_portrait[y:y + 8, x:x + 8] = 152
        soft_portrait = cv2.GaussianBlur(soft_portrait, (3, 3), 0.7)

        emb = np.ones(512, dtype=np.float32) / float(np.sqrt(512.0))
        fake_face = SimpleNamespace(
            bbox=np.array([70.0, 60.0, 250.0, 260.0], dtype=np.float32),
            det_score=0.92,
            normed_embedding=emb,
            # Mild ~40 deg yaw (nose shifted right between eyes)
            kps=np.array([[130.0, 130.0], [190.0, 130.0], [181.0, 155.0], [135.0, 200.0], [185.0, 200.0]], dtype=np.float32),
        )

        engine = IdentityEngine.__new__(IdentityEngine)
        engine.cfg = PoseIDConfig()
        engine.rec_model = None
        engine.face_app = SimpleNamespace(get=lambda _img: [fake_face])
        strict_gate = QualityGate(PoseIDConfig().quality_gate)

        # Strict live-video mode rejects soft/40-deg portrait, preserving exact rejection reason
        res_strict, q_strict = extract_clean_face_from_image(soft_portrait, strict_gate, engine, perception=None, upload_mode=False)
        self.assertIsNone(res_strict)
        self.assertIsNotNone(q_strict)
        assert q_strict is not None
        self.assertIn(q_strict.rejection_reason, ("extreme_yaw", "blurry"))

        # Upload & Enroll mode accepts mild yaw & soft portrait cleanly and registers via PoseIDWebService
        svc = PoseIDWebService.__new__(PoseIDWebService)
        svc._infer_lock = threading.Lock()
        svc._state_lock = threading.RLock()
        svc._events = collections.deque(maxlen=50)
        svc._event_seq = 0
        svc.on_registry_mutation = None

        with tempfile.TemporaryDirectory() as tmp:
            cfg = PoseIDConfig()
            cfg.registry.db_path = str(Path(tmp) / "up.db")
            cfg.registry.index_path = str(Path(tmp) / "up.faiss")
            reg = EmbeddingRegistry(cfg.registry)
            fake_perc = SimpleNamespace(detect_single=lambda _img: [], device="cpu")
            svc.pipeline = PoseIDPipeline(cfg, perception=fake_perc, quality_gate=strict_gate, identity_engine=engine, registry=reg)

            status, body = svc.enroll_images(name="UploadUser", images=[soft_portrait], force=False, tag="web_upload")
            self.assertEqual(status, 200, msg=f"Upload enroll failed: {body}")
            self.assertEqual(body["accepted_count"], 1)
            self.assertEqual(body["person"]["name"], "UploadUser")
            reg.close()

    def test_consensus_registry_scoring_and_cloud_env_overrides(self) -> None:
        import os
        from unittest.mock import patch
        from src.config import load_config
        from src.registry import EmbeddingRegistry
        from src.config import RegistryConfig

        with patch.dict(
            os.environ,
            {
                "POSEID_POSE_MODEL": "yolo11m-pose.pt",
                "POSEID_MIN_FACE_PX": "48",
                "POSEID_FACE_DET_THRESH": "0.60",
                "POSEID_REVERIFY_INTERVAL": "12",
            },
            clear=False,
        ):
            cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
            self.assertEqual(cfg.perception.pose_model, "yolo11m-pose.pt")
            self.assertEqual(cfg.quality_gate.min_face_width, 48)
            self.assertEqual(cfg.quality_gate.min_face_height, 48)
            self.assertAlmostEqual(cfg.identity.face_det_thresh, 0.60)
            self.assertEqual(cfg.identity.reverify_interval, 12)

        rng = np.random.default_rng(11)
        core = rng.standard_normal(512).astype(np.float32)
        core /= np.linalg.norm(core)
        outlier = rng.standard_normal(512).astype(np.float32)
        outlier -= np.dot(outlier, core) * core
        outlier /= np.linalg.norm(outlier)

        with tempfile.TemporaryDirectory() as tmp:
            reg = EmbeddingRegistry(RegistryConfig(db_path=str(Path(tmp) / "c.db"), index_path=str(Path(tmp) / "c.faiss")))
            # Person has 4 core samples + 1 stray outlier sample
            reg.register_person("PersonA", np.stack([core, core, core, core, outlier], axis=0))
            # Query matching ONLY the stray outlier must be dampened below 1.0 by 15% centroid consensus
            scores_out = reg.search_top_persons(outlier)
            self.assertLess(scores_out.sim_1, 0.92)
            self.assertGreater(scores_out.sim_1, 0.80)
            reg.close()


if __name__ == "__main__":
    unittest.main()

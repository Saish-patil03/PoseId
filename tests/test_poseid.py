"""Unit and integration tests for PoseID (runs full suite when ML deps are installed)."""

from __future__ import annotations

import tempfile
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


if __name__ == "__main__":
    unittest.main()

import unittest

from app.scan_models import CameraIntrinsics, CameraPose, ScanFrame, ScanRequest
from app.services.scan_engine import ScanEngine


class ScanEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = ScanEngine()

    def test_scan_updates_coverage_and_next_view(self) -> None:
        req = ScanRequest(
            scanSessionId="session-a",
            frames=[
                ScanFrame(
                    frameId="f1",
                    pose=CameraPose(position=[0.0, 0.0, 1.4], rotation=[0.0, 0.0, 0.0, 1.0]),
                    intrinsics=CameraIntrinsics(fx=500, fy=500, cx=320, cy=240, width=640, height=480),
                    keypoints3d=[[1.0, 0.2, 1.0], [1.3, 0.1, 0.9], [1.1, -0.2, 1.1]],
                )
            ],
        )
        next_view = self.engine.ingest_scan(req)
        self.assertGreaterEqual(next_view.coverage, 0.0)
        self.assertEqual(len(next_view.next_position), 3)

        snapshot = self.engine.coverage("session-a")
        self.assertGreater(snapshot.voxel_count, 0)

    def test_next_view_without_session_returns_default(self) -> None:
        next_view = self.engine.next_view("missing")
        self.assertEqual(next_view.direction, "forward")
        self.assertEqual(next_view.coverage, 0.0)


if __name__ == "__main__":
    unittest.main()

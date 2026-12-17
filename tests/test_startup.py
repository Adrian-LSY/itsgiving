"""Headless regression tests for issue #4: capture-size validation and cleanup.

Every camera, detector, virtual camera and window call here is a fake. Nothing
opens a webcam, a preview window or a virtual-camera device, and the tracked
calibration.json is never read: HERE points at a temporary directory throughout.
"""
import contextlib
import io
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

import its_giving
import its_giving_v2

FRAME = np.zeros((48, 64, 3), np.uint8)
EMPTY_RESULT = types.SimpleNamespace(
    face_landmarks=[], face_blendshapes=[], hand_landmarks=[], pose_landmarks=[])
MODEL_PATHS = {name: os.path.join("/models", name) for name in
               ("face_landmarker.task", "hand_landmarker.task", "pose_landmarker_lite.task")}
BASE_ARGV = ["--skip-check", "--size", "640x480"]


class FakeCamera:
    def __init__(self, frames=10, opened=True):
        self.remaining = frames
        self.opened = opened
        self.released = False
        self.sizes = []
        self.reads = 0

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.sizes.append((prop, value))
        return True

    def read(self):
        self.reads += 1
        if not self.opened or self.remaining <= 0:
            return False, None
        self.remaining -= 1
        return True, FRAME.copy()

    def release(self):
        self.released = True


class FakeDetector:
    def __init__(self, kind="face"):
        self.kind = kind
        self.closed = False

    def detect_for_video(self, image, timestamp):
        return EMPTY_RESULT

    def close(self):
        self.closed = True


class FakeVcam:
    device = "Fake Virtual Camera"

    def __init__(self):
        self.closed = False
        self.sent = 0

    def send(self, frame):
        self.sent += 1

    def sleep_until_next_frame(self):
        pass

    def close(self):
        self.closed = True


def _landmarker(factory):
    return types.SimpleNamespace(create_from_options=factory)


@contextlib.contextmanager
def headless(module, camera, vcam=None, face=None, hand=None, pose=None, key=None):
    """Run main() with fake devices, detectors, windows and a temporary HERE."""
    created = []
    captures = []
    windows = []

    def detector_factory(kind):
        def make(options):
            detector = FakeDetector(kind)
            created.append(detector)
            return detector
        return make

    def capture(index):
        captures.append(index)
        return camera

    def destroy_windows():
        windows.append(True)

    face = face or detector_factory("face")
    hand = hand or detector_factory("hand")
    pose = pose or detector_factory("pose")
    key = key or (lambda delay: ord("q"))

    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        patch = stack.enter_context
        patch(mock.patch.object(module, "HERE", tmp))
        patch(mock.patch.object(module, "ensure_models", lambda: MODEL_PATHS))
        patch(mock.patch.object(module, "preflight", lambda path: None))
        patch(mock.patch.object(module, "load_assets", lambda poses: dict.fromkeys(poses, object())))
        patch(mock.patch.object(module, "open_virtual_camera", lambda width, height: vcam))
        patch(mock.patch.object(module.cv2, "VideoCapture", capture))
        patch(mock.patch.object(module.cv2, "imshow", lambda *args, **kwargs: None))
        patch(mock.patch.object(module.cv2, "waitKey", key))
        patch(mock.patch.object(module.cv2, "destroyAllWindows", destroy_windows))
        patch(mock.patch.object(module.mp_tasks, "BaseOptions", lambda **kwargs: object()))
        for name in ("Face", "Hand", "Pose"):
            patch(mock.patch.object(module.vision, name + "Landmarker", _landmarker(face if name == "Face" else
                                                                                    hand if name == "Hand" else pose)))
            patch(mock.patch.object(module.vision, name + "LandmarkerOptions", lambda **kwargs: object()))
        yield {"detectors": created, "captures": captures, "windows": windows, "home": tmp}


class StartupCleanup:
    """Shared cases for both entry points; subclasses name the module."""

    module = None

    def test_malformed_and_non_positive_sizes_stop_before_any_device(self):
        bad_sizes = ["", "  ", "640", "640x", "x480", "640x480x2", "six hundred",
                     "0x480", "640x0", "0x0", "-640x480", "640x-480", "64.0x48.0", "640*480"]
        for bad in bad_sizes:
            with self.subTest(size=bad):
                with mock.patch.object(self.module, "ensure_models") as models, \
                        mock.patch.object(self.module.cv2, "VideoCapture") as capture:
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                        self.module.main(["--size", bad])
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn("--size", err.getvalue())
                models.assert_not_called()
                capture.assert_not_called()

    def test_size_is_parsed_into_two_positive_integers(self):
        self.assertEqual(self.module.parse_args([]).size, (1280, 720))
        self.assertEqual(self.module.parse_args(["--size", "640x480"]).size, (640, 480))
        self.assertEqual(self.module.parse_args(["--size", "800X600"]).size, (800, 600))
        self.assertEqual(self.module.parse_args(["--size", " 1024 x 768 "]).size, (1024, 768))

    def test_open_camera_applies_the_parsed_size(self):
        camera = FakeCamera()
        with mock.patch.object(self.module.cv2, "VideoCapture", lambda index: camera):
            self.assertIs(self.module.open_camera(1, (640, 480)), camera)
        self.assertEqual(camera.sizes, [(self.module.cv2.CAP_PROP_FRAME_WIDTH, 640),
                                        (self.module.cv2.CAP_PROP_FRAME_HEIGHT, 480)])

    def test_open_camera_releases_the_device_when_sizing_fails(self):
        class ExplodingCamera(FakeCamera):
            def set(self, prop, value):
                raise RuntimeError("driver refused the size")

        camera = ExplodingCamera()
        with mock.patch.object(self.module.cv2, "VideoCapture", lambda index: camera):
            with self.assertRaises(RuntimeError):
                self.module.open_camera(0, (640, 480))
        self.assertTrue(camera.released)

    def test_startup_frame_stops_at_the_first_failed_read(self):
        self.assertIsNone(self.module.startup_frame(FakeCamera(frames=2)))
        frame = self.module.startup_frame(FakeCamera(frames=5))
        self.assertEqual(frame.shape, FRAME.shape)
        self.assertIsNone(self.module.startup_frame(FakeCamera(opened=False)))

    def test_camera_read_failure_releases_camera_and_windows(self):
        camera = FakeCamera(frames=0)
        with headless(self.module, camera) as state:
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    self.module.main(BASE_ARGV)
        self.assertIn("Could not read from camera 0", str(ctx.exception))
        self.assertTrue(camera.released)
        self.assertEqual(state["detectors"], [])
        self.assertEqual(state["windows"], [True])

    def test_partial_detector_startup_closes_everything_opened_so_far(self):
        vcam = FakeVcam()

        def failing_hand(options):
            raise RuntimeError("hand model failed to load")

        camera = FakeCamera()
        with headless(self.module, camera, vcam=vcam, hand=failing_hand) as state:
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    self.module.main(BASE_ARGV)
        self.assertTrue(camera.released)
        self.assertTrue(vcam.closed)
        self.assertEqual([d.kind for d in state["detectors"]], ["face"])
        self.assertTrue(state["detectors"][0].closed)
        self.assertEqual(state["windows"], [True])

    def test_normal_shutdown_releases_camera_detectors_virtual_camera_and_windows(self):
        vcam = FakeVcam()
        camera = FakeCamera()
        with headless(self.module, camera, vcam=vcam) as state:
            with contextlib.redirect_stdout(io.StringIO()):
                self.module.main(BASE_ARGV)
        self.assertTrue(camera.released)
        self.assertTrue(vcam.closed)
        self.assertGreaterEqual(vcam.sent, 1)
        self.assertEqual([d.kind for d in state["detectors"]], ["face", "hand", "pose"])
        self.assertTrue(all(d.closed for d in state["detectors"]))
        self.assertEqual(state["windows"], [True])

    def test_shutdown_releases_newest_first_once_and_survives_errors(self):
        order = []

        class Recorder:
            def __init__(self, label):
                self.label = label

            def close(self):
                order.append(self.label)

            def release(self):
                order.append(self.label)

        class Angry:
            def close(self):
                order.append("angry")
                raise RuntimeError("already gone")

        resources = self.module.Shutdown()
        resources.own(Recorder("camera"), "release")
        resources.own(Angry())
        resources.own(Recorder("vcam"))
        resources.close()
        self.assertEqual(order, ["vcam", "angry", "camera"])
        resources.close()
        self.assertEqual(order, ["vcam", "angry", "camera"])


class TestFixedThresholdEntryPoint(StartupCleanup, unittest.TestCase):
    module = its_giving


class TestCalibratedEntryPoint(StartupCleanup, unittest.TestCase):
    module = its_giving_v2


class VirtualCameraFallback(unittest.TestCase):
    """The preview-only fallback must survive a virtual camera that will not open."""

    def test_unavailable_virtual_camera_falls_back_to_preview(self):
        def refuse(**kwargs):
            raise RuntimeError("no virtual camera device")

        out = io.StringIO()
        with mock.patch.dict(sys.modules, {"pyvirtualcam": types.SimpleNamespace(Camera=refuse)}):
            with contextlib.redirect_stdout(out):
                for module in (its_giving, its_giving_v2):
                    with self.subTest(module=module.__name__):
                        self.assertIsNone(module.open_virtual_camera(64, 48))
        self.assertIn("Preview-only", out.getvalue())

    def test_available_virtual_camera_is_returned(self):
        vcam = FakeVcam()
        module_stub = types.SimpleNamespace(Camera=lambda **kwargs: vcam, PixelFormat=types.SimpleNamespace(BGR="BGR"))
        with mock.patch.dict(sys.modules, {"pyvirtualcam": module_stub}):
            with contextlib.redirect_stdout(io.StringIO()):
                for module in (its_giving, its_giving_v2):
                    with self.subTest(module=module.__name__):
                        self.assertIs(module.open_virtual_camera(64, 48), vcam)


class CalibrationCleanup(unittest.TestCase):
    """v2 calibration must release the camera, detector and windows too."""

    module = its_giving_v2

    def test_failed_calibration_releases_camera_detector_and_windows(self):
        camera = FakeCamera(frames=5)
        with headless(self.module, camera) as state:
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    self.module.main(["--calibrate", "--skip-check"])
        self.assertEqual(ctx.exception.code, 1)
        self.assertTrue(camera.released)
        self.assertEqual([d.kind for d in state["detectors"]], ["face"])
        self.assertTrue(state["detectors"][0].closed)
        self.assertEqual(state["windows"], [True])

    def test_completed_calibration_releases_devices(self):
        camera = FakeCamera()
        saved = []

        class BaselineStub:
            def save(self, path):
                saved.append(path)

        with headless(self.module, camera) as state:
            with contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(self.module, "run_calibration", lambda *args: BaselineStub()):
                self.module.main(["--calibrate", "--skip-check"])
        self.assertTrue(camera.released)
        self.assertEqual([d.kind for d in state["detectors"]], ["face"])
        self.assertTrue(state["detectors"][0].closed)
        self.assertEqual(state["windows"], [True])
        self.assertEqual(len(saved), 1)
        self.assertEqual(os.path.dirname(saved[0]), state["home"])

    def test_calibration_save_failure_exits_unsuccessfully_and_releases_devices(self):
        camera = FakeCamera()
        baseline = mock.Mock()
        baseline.save.side_effect = OSError("disk full")
        errors = io.StringIO()

        with headless(self.module, camera) as state:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors), \
                    mock.patch.object(self.module, "run_calibration", return_value=baseline):
                with self.assertRaises(SystemExit) as ctx:
                    self.module.main(["--calibrate", "--skip-check"])

        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("disk full", errors.getvalue())
        self.assertTrue(camera.released)
        self.assertTrue(state["detectors"][0].closed)
        self.assertEqual(state["windows"], [True])

    def test_calibration_exception_still_releases_devices(self):
        camera = FakeCamera()

        def explode(*args):
            raise RuntimeError("calibration frame failed")

        with headless(self.module, camera) as state:
            with contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(self.module, "run_calibration", explode):
                with self.assertRaises(RuntimeError):
                    self.module.main(["--calibrate", "--skip-check"])
        self.assertTrue(camera.released)
        self.assertTrue(state["detectors"][0].closed)
        self.assertEqual(state["windows"], [True])


if __name__ == "__main__":
    unittest.main()

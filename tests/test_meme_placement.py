"""Headless regression tests for issue #12: the meme sits above the face.

The placement tests call the shared pure function with synthetic geometry.
The main-loop tests run each entry point with fake camera, detectors and
window, force a reaction with its preview key, and record what the overlay is
asked to draw. Nothing here opens a webcam, a model or a window.
"""
import contextlib
import io
import math
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import its_giving  # noqa: E402
import its_giving_v2  # noqa: E402
import meme_placement  # noqa: E402
from meme_placement import (  # noqa: E402
    BROW_CLEARANCE, HEIGHT_STEP, MEME_FACE_HEIGHTS, MIN_MEME_FACE_HEIGHTS, place_meme)
from reaction_keys import PREVIEW_KEYS  # noqa: E402

PROGRAMS = (its_giving, its_giving_v2)
W, H = 640, 480

# Synthetic face: box y 0.20..0.80 of the frame, brow line at 0.30, eyes at 0.42.
BROW_PX = 0.30 * H
EYE_PX = 0.42 * H
FACE_PX = 0.60 * H


class PlacementTest(unittest.TestCase):
    """The pure function: where the meme goes for a given face."""

    def test_both_entry_points_share_one_placement(self):
        self.assertIs(its_giving.place_meme, place_meme)
        self.assertIs(its_giving_v2.place_meme, place_meme)
        self.assertIs(meme_placement.place_meme, place_meme)

    def test_centred_face_puts_the_meme_above_the_eyebrows(self):
        rect = place_meme(W, H, 1.5, W / 2, 240, 100)
        self.assertEqual(len(rect), 4)
        x, y, height, width = rect
        self.assertLessEqual(y + height, 240, "the meme must end above the eyebrow line")
        self.assertGreaterEqual(y, 0, "there is room, so the whole meme is in the frame")
        self.assertGreaterEqual(x, 0)
        self.assertLessEqual(x + width, W)
        self.assertAlmostEqual(x + width / 2, W / 2, delta=1, msg="centred on the face")
        self.assertAlmostEqual(width, height * 1.5, delta=1.5)
        self.assertEqual(height % HEIGHT_STEP, 0)
        self.assertLessEqual(height, 100)
        self.assertGreaterEqual(height, 0.9 * 100, "about one face height")

    def test_face_near_the_top_shrinks_the_meme(self):
        centred = place_meme(W, H, 1.5, W / 2, 240, 100)[2]
        x, y, height, width = place_meme(W, H, 1.5, W / 2, 70, 100)
        self.assertLess(height, centred, "less room above the brow means a smaller meme")
        self.assertGreaterEqual(y, 0)
        self.assertLessEqual(y + height, 70)
        self.assertLessEqual(x + width, W)

    def test_extreme_top_stops_at_the_minimum_and_keeps_off_the_eyes(self):
        floor = 100 * MIN_MEME_FACE_HEIGHTS
        x, y, height, width = place_meme(W, H, 1.5, W / 2, 10, 100)
        self.assertGreaterEqual(height, floor, "never smaller than the floor")
        self.assertLessEqual(height, math.ceil(floor / HEIGHT_STEP) * HEIGHT_STEP)
        self.assertLess(y, 0, "the top runs past the frame edge once the floor is reached")
        self.assertLessEqual(y + height, 10, "the bottom still rests above the eyebrows")
        self.assertLess(y + height, EYE_PX)
        self.assertLessEqual(x + width, W)

    def test_face_at_a_side_edge_keeps_the_meme_inside_the_frame(self):
        for center_x in (5, 30, W - 5):
            with self.subTest(center_x=center_x):
                x, y, height, width = place_meme(W, H, 1.5, center_x, 240, 100)
                self.assertGreaterEqual(x, 0)
                self.assertLessEqual(x + width, W)
                self.assertLessEqual(y + height, 240)

    def test_wide_meme_is_narrowed_to_fit_the_frame(self):
        aspect = 8.0
        x, y, height, width = place_meme(W, H, aspect, W / 2, 240, 100)
        self.assertLessEqual(width, W)
        self.assertGreaterEqual(x, 0)
        self.assertAlmostEqual(width, height * aspect, delta=1.5)
        self.assertLessEqual(y + height, 240)

    def test_tall_meme_stays_inside_the_frame(self):
        x, y, height, width = place_meme(W, H, 0.4, W / 2, 240, 100)
        self.assertLessEqual(y + height, 240)
        self.assertGreaterEqual(y, 0)
        self.assertAlmostEqual(width, height * 0.4, delta=1.5)
        self.assertLessEqual(x + width, W)
        self.assertGreaterEqual(height, 0.9 * 100)

    def test_one_face_height_is_the_named_default(self):
        self.assertEqual(MEME_FACE_HEIGHTS, 1.0)
        self.assertGreater(MIN_MEME_FACE_HEIGHTS, 0.0)
        self.assertLess(MIN_MEME_FACE_HEIGHTS, 1.0)
        self.assertGreaterEqual(BROW_CLEARANCE, 0.0)


# ---------------------------------------------------------------------------
# Main loop: both entry points, every reaction its preview key can show.


FRAME = np.zeros((H, W, 3), np.uint8)
EMPTY_RESULT = types.SimpleNamespace(
    face_landmarks=[], face_blendshapes=[], hand_landmarks=[], gestures=[], pose_landmarks=[])
MODEL_PATHS = {name: os.path.join("/models", name) for name in
               ("face_landmarker.task", "gesture_recognizer.task", "pose_landmarker_lite.task")}
WARMUP = 20
BASE_ARGV = ["--skip-check", "--no-vcam"]


def synthetic_landmarks():
    """478 landmarks for a face centred in the frame, brows above the eyes."""
    rng = np.random.default_rng(12)
    pts = rng.uniform([0.30, 0.35], [0.70, 0.75], size=(478, 2))
    pts[1] = (0.50, 0.50)      # nose
    pts[10] = (0.50, 0.20)     # top of forehead
    pts[152] = (0.50, 0.80)    # chin
    pts[234] = (0.30, 0.50)    # right cheek edge
    pts[454] = (0.70, 0.50)    # left cheek edge
    pts[105] = (0.44, 0.30)    # right upper brow
    pts[334] = (0.56, 0.30)    # left upper brow
    pts[33] = (0.42, 0.42)     # right eye
    pts[263] = (0.58, 0.42)    # left eye
    pts[13] = (0.50, 0.62)     # mouth
    pts[14] = (0.50, 0.62)
    return [types.SimpleNamespace(x=float(px), y=float(py)) for px, py in pts]


class FakeCamera:
    def __init__(self, frames):
        self.remaining = frames
        self.released = False

    def isOpened(self):
        return True

    def set(self, prop, value):
        return True

    def read(self):
        if self.remaining <= 0:
            return False, None
        self.remaining -= 1
        return True, FRAME.copy()

    def release(self):
        self.released = True


class FakeDetector:
    def __init__(self, result):
        self.result = result

    def detect_for_video(self, image, timestamp):
        return self.result

    recognize_for_video = detect_for_video

    def close(self):
        pass


class FakeAsset:
    def __init__(self, aspect=1.5, total=100):
        self.aspect = aspect
        self.total = total  # one still frame's 100 ms, as a loaded still gives

    def frame_at(self, ms):
        return 0

    def scaled(self, idx, height):
        width = max(1, int(round(height * self.aspect)))
        return np.zeros((height, width, 4), np.uint8)


def _landmarker(factory):
    return types.SimpleNamespace(create_from_options=factory)


@contextlib.contextmanager
def running(module, frames, face_result, key, asset, drawn, step=0.0, quit_after=0):
    """Run main() headless; press `key` after the warm-up, then quit.

    `step` advances a fake clock by that many seconds on every monotonic() call,
    so a two-second window passes in a handful of frames. `quit_after` keeps the
    loop running that many frames past the press before it quits.
    """
    calls = {"n": 0}
    quit_at = WARMUP + 1 + quit_after

    def factory(result):
        def make(options):
            return FakeDetector(result)
        return make

    def wait_key(delay):
        n = calls["n"]
        calls["n"] += 1
        if n == WARMUP:
            return ord(key)
        if n >= quit_at:
            return ord("q")
        return -1

    def record_overlay(frame, sprite, x, y):
        drawn.append((x, y, sprite.shape[0], sprite.shape[1]))

    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        patch = stack.enter_context
        patch(mock.patch.object(module, "HERE", tmp))
        patch(mock.patch.object(module, "ensure_models", lambda: MODEL_PATHS))
        patch(mock.patch.object(module, "preflight", lambda *paths: None))
        patch(mock.patch.object(module, "load_assets", lambda poses: {p: asset for p in poses}))
        patch(mock.patch.object(module, "open_virtual_camera", lambda width, height: None))
        patch(mock.patch.object(module.cv2, "VideoCapture", lambda index: FakeCamera(frames)))
        patch(mock.patch.object(module.cv2, "imshow", lambda *args, **kwargs: None))
        patch(mock.patch.object(module.cv2, "waitKey", wait_key))
        patch(mock.patch.object(module.cv2, "destroyAllWindows", lambda: None))
        patch(mock.patch.object(module, "overlay", record_overlay))
        patch(mock.patch.object(module.mp_tasks, "BaseOptions", lambda **kwargs: object()))
        for name, result in (("FaceLandmarker", face_result), ("GestureRecognizer", EMPTY_RESULT),
                             ("PoseLandmarker", EMPTY_RESULT)):
            patch(mock.patch.object(module.vision, name, _landmarker(factory(result))))
            patch(mock.patch.object(module.vision, name + "Options", lambda **kwargs: object()))
        if step:
            clock = {"t": 1000.0}

            def monotonic():
                clock["t"] += step
                return clock["t"]

            patch(mock.patch.object(module.time, "monotonic", monotonic))
        with contextlib.redirect_stdout(io.StringIO()):
            module.main(BASE_ARGV)
        yield


class MainLoopPlacement(unittest.TestCase):
    """Every reaction with a preview key is drawn above the brow line."""

    def test_each_previewed_reaction_is_drawn_above_the_brows(self):
        face_result = types.SimpleNamespace(
            face_landmarks=[synthetic_landmarks()], face_blendshapes=[],
            hand_landmarks=[], pose_landmarks=[])
        for module in PROGRAMS:
            for pose in [p for p in module.POSES if p in PREVIEW_KEYS]:
                with self.subTest(program=module.__name__, pose=pose):
                    drawn = []
                    with running(module, frames=WARMUP + 8, face_result=face_result,
                                 key=PREVIEW_KEYS[pose], asset=FakeAsset(), drawn=drawn):
                        pass
                    self.assertTrue(drawn, "the forced reaction should be drawn")
                    for x, y, height, width in drawn:
                        self.assertGreaterEqual(x, 0)
                        self.assertLessEqual(x + width, W)
                        self.assertLessEqual(y + height, BROW_PX,
                                             "the meme must stay above the eyebrow line")
                        self.assertLess(y + height, EYE_PX, "and clear of the eyes")

    def test_spin_still_shows_with_no_face_in_frame(self):
        for module in PROGRAMS:
            with self.subTest(program=module.__name__):
                drawn = []
                with running(module, frames=WARMUP + 8, face_result=EMPTY_RESULT,
                             key=PREVIEW_KEYS["spin"], asset=FakeAsset(), drawn=drawn):
                    pass
                self.assertTrue(drawn, "spin has no face to sit above, and still shows")
                for x, y, height, width in drawn:
                    self.assertGreaterEqual(x, 0)
                    self.assertLessEqual(x + width, W)
                    self.assertGreaterEqual(y, 0)
                    self.assertLessEqual(y + height, H)


if __name__ == "__main__":
    unittest.main()

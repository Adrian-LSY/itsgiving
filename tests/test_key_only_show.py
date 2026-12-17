"""Headless main-loop tests for a key-only reaction's show time.

A key-only reaction plays its image once and is then cleared; every other
preview key still lingers for the ten-frame hold. These run main() through the
harness in tests/test_meme_placement.py, with a fake clock so the two- and
five-second windows pass in a handful of frames.

    python -m unittest discover -s tests
"""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import its_giving
import its_giving_v2
from reaction_keys import PREVIEW_KEYS, show_seconds
from tests.test_meme_placement import FakeAsset, WARMUP, running, synthetic_landmarks

PROGRAMS = (its_giving, its_giving_v2)

# A face in frame and no hands, so decide() picks nothing and only the key
# press can put a reaction on screen.
FACE_RESULT = types.SimpleNamespace(
    face_landmarks=[synthetic_landmarks()], face_blendshapes=[],
    hand_landmarks=[], gestures=[], pose_landmarks=[])

# The loop reads the clock twice a frame, so this is a 0.5-second frame.
STEP = 0.25
FRAME_SECONDS = 2 * STEP
FRAMES_AFTER = 24


def drawn_frames(module, key, asset, after=FRAMES_AFTER):
    """How many frames the overlay was asked to draw after the key press."""
    drawn = []
    with running(module, frames=WARMUP + after + 2, face_result=FACE_RESULT, key=key,
                 asset=asset, drawn=drawn, step=STEP, quit_after=after):
        pass
    return len(drawn)


class MainLoopShowTime(unittest.TestCase):
    """A key-only clip clears when its loop ends; other keys keep the hold."""

    def test_a_key_only_clip_is_drawn_for_its_loop_and_then_cleared(self):
        pose = "subway_surfers"
        asset = FakeAsset(total=5000)
        frames = int(show_seconds(pose, asset.total) / FRAME_SECONDS)
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                drawn = drawn_frames(program, PREVIEW_KEYS[pose], asset)
                self.assertGreaterEqual(drawn, frames - 1)
                self.assertLessEqual(drawn, frames + 1)  # gone, with no hold after the loop

    def test_a_two_second_key_still_lingers_for_the_hold(self):
        pose = "heart"
        asset = FakeAsset(total=100)
        frames = int(show_seconds(pose, asset.total) / FRAME_SECONDS)
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                drawn = drawn_frames(program, PREVIEW_KEYS[pose], asset)
                self.assertGreaterEqual(drawn, frames + program.HOLD_FRAMES - 2)


if __name__ == "__main__":
    unittest.main()

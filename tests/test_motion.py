"""Headless tests for the hand-motion measure behind talking_to_wall.

Every hand here is a palm position and the face width that scales it; nothing
opens a camera.

    python -m unittest discover -s tests

The value returned is the smoothed speed of the slower of two hands, and zero
unless two hands are in frame and both were tracked from the frame before, so
one hand moving, or one hand alone, stays below T["gesture"].
"""
import os
import sys
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import its_giving
import its_giving_v2

PROGRAMS = (its_giving, its_giving_v2)

# One face width is 100 px, so 10 px a frame is 0.1 face widths a frame.
FACE = types.SimpleNamespace(w=100.0)


def hand(x, y=100.0):
    return types.SimpleNamespace(palm=np.array([x, y], float))


def run(motion, frames):
    value = 0.0
    for palms in frames:
        value = motion.update(palms, FACE)
    return value


class MotionTest(unittest.TestCase):

    def test_two_hands_moving_rise_above_the_threshold(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                motion = program.Motion()
                value = run(motion, [[hand(100 + 10 * i), hand(400 + 10 * i)] for i in range(6)])
                self.assertGreater(value, program.T["gesture"])
                self.assertEqual(len(motion.speeds), 2)
                for speed in motion.speeds:
                    self.assertAlmostEqual(speed, 0.1, places=2)

    def test_one_hand_moving_and_one_still_stays_at_zero(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                motion = program.Motion()
                value = run(motion, [[hand(100 + 10 * i), hand(400)] for i in range(10)])
                self.assertEqual(value, 0.0)
                self.assertAlmostEqual(motion.speeds[0], 0.1, places=2)
                self.assertEqual(motion.speeds[1], 0.0)

    def test_one_hand_alone_stays_at_zero(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                motion = program.Motion()
                value = run(motion, [[hand(100 + 10 * i)] for i in range(10)])
                self.assertEqual(value, 0.0)
                self.assertEqual(motion.speeds, [None])

    def test_the_slower_hand_sets_the_value(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                motion = program.Motion()
                value = run(motion, [[hand(100 + 20 * i), hand(400 + 2 * i)] for i in range(10)])
                self.assertLess(value, program.T["gesture"])
                self.assertGreater(value, 0.01)
                self.assertAlmostEqual(motion.speeds[0], 0.2, places=2)
                self.assertAlmostEqual(motion.speeds[1], 0.02, places=2)

    def test_a_jump_over_a_face_width_is_ignored(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                motion = program.Motion()
                motion.update([hand(100), hand(400)], FACE)
                value = motion.update([hand(110), hand(700)], FACE)
                self.assertEqual(value, 0.0)
                self.assertEqual(motion.speeds, [0.1, None])


class HudTest(unittest.TestCase):
    """The HUD's gesture readout carries both hand speeds."""

    def test_the_gesture_line_shows_both_speeds(self):
        debug = {"hands": 2, "jaw": 0.02, "gesture": 0.108, "elbows_up": False,
                 "palm": [-0.80, -0.82], "speeds": [0.12, 0.11]}
        frame = np.zeros((480, 640, 3), np.uint8)
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                with mock.patch.object(program.cv2, "putText") as put_text:
                    if program is its_giving_v2:
                        program.draw_hud(frame, "talking_to_wall", "talking_to_wall", debug,
                                         None, [], None, program.Baseline())
                    else:
                        program.draw_hud(frame, "talking_to_wall", "talking_to_wall", debug,
                                         None, [], None)
                lines = " ".join(call.args[1] for call in put_text.call_args_list)
                self.assertIn("gesture 0.108 (0.12 0.11)", lines)


if __name__ == "__main__":
    unittest.main()

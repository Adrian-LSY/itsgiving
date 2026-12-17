"""Headless tests for the thumbs_up reaction and the gesture recogniser swap.

The reaction cases reuse the synthetic hands and face from
tests/test_dont_know.py. The smoke case runs the real GestureRecognizer through
build_detectors() and hands_from_result(), the code path the loop uses, on
frames of a bundled image, so the detector swap is exercised end to end without
a camera.

    python -m unittest discover -s tests
"""
import os
import sys
import unittest

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import its_giving
import its_giving_v2
from tests.test_dont_know import (FakeFace, cover_nose_hands, crashing_out_hands, heart_hands,
                                  make_hand, pose_hands, time_out_hands)

PROGRAMS = (its_giving, its_giving_v2)

# What the recogniser can name. Anything in here is a legal reading of a hand.
GESTURES = ("None", "Closed_Fist", "Open_Palm", "Pointing_Up", "Thumb_Down",
            "Thumb_Up", "Victory", "ILoveYou")


def hands_with(program, shapes, gestures):
    hands = []
    for i, shape in enumerate(shapes):
        name, score = gestures[i] if i < len(gestures) else ("None", 0.0)
        hands.append(program.Hand(shape.image, 1.0, 1.0, shape.world, name, score))
    return hands


def verdict(program, face, shapes, gestures, movement=0.0, m=None):
    hands = hands_with(program, shapes, gestures)
    if program is its_giving_v2:
        measures = m if m is not None else {"jaw": face.b("jawOpen"), "z_jaw": 0.0}
        return program.decide(face, hands, None, movement, measures)[0]
    return program.decide(face, hands, None, movement)[0]


def flirty_hand():
    """One hand with its index fingertip on the mouth."""
    return make_hand((280, 420), (0, -1, 0), (0.9, 0.1, 0.3), right_side=False, width=40.0,
                     overrides={8: (320, 360)})


def nose_pinch_hand():
    """One hand with its thumb and index pinched at the nose."""
    return make_hand((280, 420), (0, -1, 0), (0.9, 0.1, 0.3), right_side=False, width=40.0,
                     overrides={4: (320, 300), 8: (323, 303)})


class ThumbsUpTest(unittest.TestCase):

    def test_a_named_thumbs_up_fires(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                one = pose_hands("shrug")[:1]
                self.assertEqual(verdict(program, FakeFace(), one, [("Thumb_Up", 0.9)]), "thumbs_up")

    def test_below_the_score_does_not_fire(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                one = pose_hands("shrug")[:1]
                self.assertIsNone(verdict(program, FakeFace(), one, [("Thumb_Up", 0.5)]))

    def test_other_named_gestures_do_not_fire(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                one = pose_hands("shrug")[:1]
                for name in ("None", "Closed_Fist", "Open_Palm", "Pointing_Up", "Thumb_Down",
                             "Victory", "ILoveYou"):
                    with self.subTest(gesture=name):
                        self.assertIsNone(verdict(program, FakeFace(), one, [(name, 0.9)]))

    def test_a_second_hand_may_be_anything(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                shapes = [pose_hands("shrug")[0], nose_pinch_hand()]
                self.assertEqual(verdict(program, FakeFace(), shapes,
                                         [("Thumb_Up", 0.9), ("None", 0.8)]), "thumbs_up")

    def test_the_two_hand_shapes_still_win(self):
        cases = [("time_out", time_out_hands(), None, 0.0),
                 ("heart", heart_hands(), None, 0.0),
                 ("cover_nose", cover_nose_hands(), None, 0.0),
                 ("crashing_out", crashing_out_hands(), {"jaw": 0.6, "z_jaw": 9.0}, 0.6)]
        for program in PROGRAMS:
            for want, shapes, m, jaw in cases:
                with self.subTest(program=program.__name__, pose=want):
                    face = FakeFace(jaw=jaw)
                    self.assertEqual(
                        verdict(program, face, shapes, [("Thumb_Up", 0.9)] * len(shapes), m=m), want)

    def test_dont_know_still_wins(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                hands = pose_hands("shrug")
                self.assertEqual(verdict(program, FakeFace(), hands,
                                         [("Thumb_Up", 0.9)] * len(hands)), "dont_know")

    def test_a_deliberate_thumbs_up_is_not_shadowed_by_one_hand_shapes(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(verdict(program, FakeFace(), [flirty_hand()],
                                         [("None", 0.0)]), "flirty")
                self.assertEqual(verdict(program, FakeFace(), [flirty_hand()],
                                         [("Thumb_Up", 0.9)]), "thumbs_up")
                self.assertEqual(verdict(program, FakeFace(), [nose_pinch_hand()],
                                         [("None", 0.0)]), "nose_closed")
                self.assertEqual(verdict(program, FakeFace(), [nose_pinch_hand()],
                                         [("Thumb_Up", 0.9)]), "thumbs_up")

    def test_a_hand_without_a_named_gesture_reads_none(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                shape = pose_hands("shrug")[0]
                hand = program.Hand(shape.image, 1.0, 1.0, shape.world)
                self.assertEqual(hand.gesture, "None")
                self.assertEqual(hand.gesture_score, 0.0)


class RecogniserSmokeTest(unittest.TestCase):
    """The real recogniser, through build_detectors() and the loop's hand builder."""

    def test_a_bundled_image_runs_through_the_loop_path(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                image = cv2.imread(os.path.join(program.HERE, "assets", "crashing_out.jpeg"))
                self.assertIsNotNone(image, "the bundled image should load")
                H, W = image.shape[:2]
                mp_img = program.mp.Image(
                    image_format=program.mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(image, program.cv2.COLOR_BGR2RGB))
                face_det, hand_det, pose_det = program.build_detectors(program.ensure_models())
                try:
                    for ts in (0, 100, 200):
                        result = hand_det.recognize_for_video(mp_img, ts)
                    hands = program.hands_from_result(result, W, H)
                finally:
                    for detector in (face_det, hand_det, pose_det):
                        detector.close()
                self.assertEqual(len(hands), 2, "the bundled image shows two hands")
                for hand in hands:
                    self.assertEqual(len(hand.palm), 2)
                    self.assertIn(hand.gesture, GESTURES)
                    self.assertGreaterEqual(hand.gesture_score, 0.0)


if __name__ == "__main__":
    unittest.main()

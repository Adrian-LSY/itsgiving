"""Headless tests for the dont_know shrug, from synthetic landmarks only.

No camera, no MediaPipe model, no window: every hand here is 21 points laid out
by hand, and the face is a stand-in with the few attributes decide() reads.

    python -m unittest discover -s tests

The scene is written in image coordinates with y pointing down, as MediaPipe
reports them. A hand is described by where its wrist is, the direction its
fingers point, whether the palm or the back of the hand faces the lens, and
whether it is the hand that lies on the right or the left side of the face.
Mirroring every x about the frame width turns that right hand into the left
one, which is what cv2.flip does to the frame before detection.
"""
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import its_giving
import its_giving_v2

PROGRAMS = (its_giving, its_giving_v2)

FRAME_W = 640.0
SQRT_HALF = 0.5 ** 0.5

# Landmark layout in palm-widths: 0 wrist, then 1-4 thumb, 5-8 index, 9-12
# middle, 13-16 ring, 17-20 little finger. First number runs along the fingers,
# second across the palm towards the thumb side.
LAYOUT = {
    0: (0.00, 0.00),
    1: (0.25, 0.60), 2: (0.40, 0.78), 3: (0.55, 0.96), 4: (0.70, 1.14),
    5: (1.00, 0.50), 6: (1.50, 0.52), 7: (2.00, 0.53), 8: (2.50, 0.54),
    9: (1.00, 0.00), 10: (1.50, 0.00), 11: (2.00, 0.00), 12: (2.50, 0.00),
    13: (1.00, -0.15), 14: (1.50, -0.13), 15: (2.00, -0.13), 16: (2.50, -0.13),
    17: (1.00, -0.50), 18: (1.50, -0.50), 19: (2.00, -0.50), 20: (2.50, -0.50),
}


def rotate(vec, degrees):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([vec[0] * c - vec[1] * s, vec[0] * s + vec[1] * c])


def make_hand(wrist, angle, palm=True, right_side=True, width=48.0, palm_ratio=0.55,
              finger=1.1, overrides=None):
    """21 landmarks for one hand, as the image would show it.

    `angle` is where the fingers point, in image degrees (0 right, -90 straight
    up). `palm=False` shows the back of the hand. `right_side` puts the hand
    where a right hand lies in a shrug; the left hand is its mirror image.
    `palm_ratio` is the palm length as a fraction of its width, so a value below
    PALM_FLAT is a hand lying flat and pointing away from the lens. `finger`
    scales the finger length past the knuckles.
    """
    fingers = rotate(np.array([1.0, 0.0]), angle)
    # The index side of a palm-to-lens right hand, in the image: with the fingers
    # pointing right the knuckles run down-and-left, which winds positive, as
    # MediaPipe reports a real raised right palm.
    index_side = rotate(np.array([SQRT_HALF, -SQRT_HALF]), angle)
    if not palm:
        index_side = -index_side
    wrist = np.array(wrist[:2], float)
    pts = {}
    for i, (along, across) in LAYOUT.items():
        reach = along if along <= 1.0 else 1.0 + (along - 1.0) * finger
        pts[i] = wrist + reach * palm_ratio * width * fingers + across * width * index_side
    if not right_side:
        pts = {i: np.array([2 * wrist[0] - p[0], p[1]]) for i, p in pts.items()}
    for i, xy in (overrides or {}).items():
        pts[i] = np.array(xy, float)
    return [types.SimpleNamespace(x=float(p[0]), y=float(p[1]), z=0.0) for _, p in sorted(pts.items())]


def mirror_hand(landmarks, frame_w=FRAME_W):
    return [types.SimpleNamespace(x=float(frame_w - p.x), y=p.y, z=p.z) for p in landmarks]


class FakeFace:
    """The attributes and blendshapes decide() reads from a real Face."""

    def __init__(self, nose_x=320.0, jaw=0.0):
        self.w, self.h = 100.0, 145.0
        self.nose = np.array([nose_x, 300.0])
        self.mouth = np.array([nose_x, 360.0])
        self.eye_y = 280.0
        self.top = np.array([nose_x, 215.0])
        self.box = (int(nose_x - 50), 215, int(nose_x + 50), 360)
        self._jaw = jaw

    def b(self, name):
        return self._jaw if name == "jawOpen" else 0.0

    def mirrored(self, frame_w=FRAME_W):
        return FakeFace(frame_w - self.nose[0], self._jaw)


class HandShape:
    """Builds the landmark list, keeping construction readable in the tests."""

    def __init__(self, wrist, angle, palm=True, right_side=True, **kwargs):
        self.points = make_hand(wrist, angle, palm=palm, right_side=right_side, **kwargs)


def shrug_hands(nose_x=320.0, palm=True, **kwargs):
    """Two flat hands, palms (or the backs of them) up, either side of the face."""
    right = HandShape((nose_x + 135, 445), -60, palm=palm, right_side=True, **kwargs).points
    left = HandShape((nose_x - 135, 445), -60, palm=palm, right_side=False, **kwargs).points
    return [right, left]


def shake_hands(nose_x=320.0, palm=True, **kwargs):
    """Two upright hands, fingers straight up, as in a wave."""
    right = HandShape((nose_x + 135, 445), -90, palm=palm, right_side=True, **kwargs).points
    left = HandShape((nose_x - 135, 445), -90, palm=palm, right_side=False, **kwargs).points
    return [right, left]


def hands_from(module, landmark_lists):
    # The synthetic points are already pixels, so the landmark-to-pixel scale is 1.
    return [module.Hand(lms, 1.0, 1.0) for lms in landmark_lists]


def verdict(module, face, landmark_lists, gesture=0.0, m=None):
    """Run one frame through decide() and return the pose it chose."""
    hands = hands_from(module, landmark_lists)
    if module is its_giving_v2:
        measures = m if m is not None else {"jaw": face.b("jawOpen"), "z_jaw": 0.0}
        return module.decide(face, hands, None, gesture, measures)[0]
    return module.decide(face, hands, None, gesture)[0]


class DontKnowTest(unittest.TestCase):

    def test_both_palms_up_fires(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(
                    verdict(program, FakeFace(), shrug_hands(), gesture=0.0), "dont_know")

    def test_both_palms_down_does_not_fire(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertIsNone(
                    verdict(program, FakeFace(), shrug_hands(palm=False), gesture=0.0))

    def test_one_hand_palm_up_does_not_fire(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                one = shrug_hands()[:1]
                self.assertIsNone(verdict(program, FakeFace(), one, gesture=0.0))

    def test_hands_straight_up_do_not_fire(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                wave = shake_hands(palm_ratio=1.05)
                self.assertIsNone(verdict(program, FakeFace(), wave, gesture=0.0))

    def test_both_palms_up_beats_talking_to_wall(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(
                    verdict(program, FakeFace(), shrug_hands(), gesture=0.5), "dont_know")

    def test_one_moving_hand_still_talks_to_the_wall(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                one = shrug_hands()[1:]
                self.assertEqual(
                    verdict(program, FakeFace(), one, gesture=0.5), "talking_to_wall")

    def test_mirroring_the_whole_scene_keeps_the_verdict(self):
        """cv2.flip reverses the winding and the hand's side together."""
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                face = FakeFace(nose_x=360.0)
                up = shrug_hands(nose_x=360.0)
                down = shrug_hands(nose_x=360.0, palm=False)
                self.assertEqual(verdict(program, face, up), "dont_know")
                self.assertEqual(
                    verdict(program, face.mirrored(), [mirror_hand(h) for h in up]), "dont_know")
                self.assertIsNone(verdict(program, face, down))
                self.assertIsNone(
                    verdict(program, face.mirrored(), [mirror_hand(h) for h in down]))

    def test_arm_count_is_modest(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertIn("dont_know", program.POSES)
                self.assertGreaterEqual(program.ARM["dont_know"], 3)
                self.assertLessEqual(program.ARM["dont_know"], 6)


class OtherTwoHandGesturesTest(unittest.TestCase):

    def test_time_out_still_wins(self):
        under = HandShape((380, 470), -90, palm=True, right_side=True, width=40.0, palm_ratio=1.05).points
        top = HandShape((330, 400), 0, palm=True, right_side=True, width=40.0, palm_ratio=1.0).points
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(verdict(program, FakeFace(), [top, under]), "time_out")

    def test_heart_still_wins(self):
        left = HandShape((280, 480), -90, palm=False, right_side=False, width=40.0, palm_ratio=1.05,
                    overrides={8: (310, 380), 4: (315, 420)}).points
        right = HandShape((360, 480), -90, palm=False, right_side=True, width=40.0, palm_ratio=1.05,
                     overrides={8: (330, 380), 4: (325, 420)}).points
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(verdict(program, FakeFace(), [left, right]), "heart")

    def test_cover_nose_still_wins(self):
        left = HandShape((280, 380), -90, palm=False, right_side=False, width=40.0,
                    overrides={0: (280, 400), 5: (295, 375), 9: (280, 370), 13: (265, 375),
                               17: (250, 380)}).points
        right = HandShape((360, 380), -90, palm=False, right_side=True, width=40.0,
                     overrides={0: (360, 400), 5: (345, 375), 9: (360, 370), 13: (375, 375),
                                17: (390, 380)}).points
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(verdict(program, FakeFace(), [left, right]), "cover_nose")

    def test_crashing_out_still_wins(self):
        left = HandShape((280, 260), -90, palm=False, right_side=False, width=40.0,
                    overrides={0: (290, 250), 5: (285, 230), 9: (280, 220), 13: (275, 230),
                               17: (270, 250)}).points
        right = HandShape((360, 260), -90, palm=False, right_side=True, width=40.0,
                     overrides={0: (350, 250), 5: (355, 230), 9: (360, 220), 13: (365, 230),
                                17: (370, 250)}).points
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                face = FakeFace(jaw=0.6)
                m = {"jaw": 0.6, "z_jaw": 9.0}
                self.assertEqual(verdict(program, face, [left, right], m=m), "crashing_out")


class PalmUpGeometryTest(unittest.TestCase):

    def test_winding_and_flatness_are_read_from_the_landmarks(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                flat_up = hands_from(program, shrug_hands()[:1])[0]
                flat_down = hands_from(program, shrug_hands(palm=False)[:1])[0]
                upright = hands_from(program, shake_hands(palm_ratio=1.05)[:1])[0]
                self.assertTrue(flat_up.flat)
                self.assertFalse(upright.flat)
                self.assertGreater(flat_up.winding, 0)    # right of the face, palm to the lens
                self.assertLess(flat_down.winding, 0)     # right of the face, back to the lens
                self.assertTrue(program.palm_up(flat_up, 320.0))
                self.assertFalse(program.palm_up(flat_down, 320.0))
                self.assertFalse(program.palm_up(upright, 320.0))

    def test_open_and_closed_hands(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                points = make_hand((320, 445), -60)
                curled = [types.SimpleNamespace(x=p.x, y=p.y, z=p.z) for p in points]
                for tip, knuckle in ((8, 6), (12, 10), (16, 14), (20, 18)):
                    curled[tip] = types.SimpleNamespace(
                        x=curled[knuckle].x, y=curled[knuckle].y, z=0.0)
                self.assertTrue(hands_from(program, [points])[0].open)
                self.assertFalse(hands_from(program, [curled])[0].open)


if __name__ == "__main__":
    unittest.main()

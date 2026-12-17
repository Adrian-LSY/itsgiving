"""Headless tests for the dont_know shrug, from synthetic landmarks only.

No camera, no MediaPipe model, no window: every hand here is 21 points laid out
by hand, in image landmarks and in world landmarks built from the same 3D hand.
The face is a stand-in with the few attributes decide() reads.

    python -m unittest discover -s tests

World landmarks are metres with x to the right, y down and z away from the lens,
as MediaPipe reports them. Each pose below uses the palm normal measured from
Adrian's webcam session in issue #15, and the shrug also uses the finger
direction measured there; the palm normal points out of the palm, and its y is
what the rule reads.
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
from reaction_keys import KEY_ONLY

PROGRAMS = (its_giving, its_giving_v2)

FRAME_W = 640.0

# Landmark layout in palm lengths: 0 wrist, then 1-4 thumb, 5-8 index, 9-12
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

# Per hand: "pn" is the palm normal out of the palm and "f" the finger
# direction, both in world axes, and f lies in the palm plane. Shrug, palms to
# the lens and palms down use the normals measured in issue #15; talking uses
# that pose's median normal (-0.33). Where the session reported only the normal,
# f is a direction within the palm plane.
POSES = {
    "shrug": {
        "left": {"pn": (0.31, -0.80, -0.52), "f": (-0.50, -0.56, 0.65)},
        "right": {"pn": (-0.44, -0.85, -0.27), "f": (0.66, -0.48, 0.57)},
    },
    "talking": {
        "left": {"pn": (0.30, -0.33, 0.89), "f": (-0.50, -0.50, 0.70)},
        "right": {"pn": (-0.30, -0.33, 0.89), "f": (0.50, -0.50, 0.70)},
    },
    "palms_to_lens": {
        "left": {"pn": (0.19, 0.10, -0.97), "f": (0.02, -0.99, -0.10)},
        "right": {"pn": (-0.33, -0.14, -0.93), "f": (0.05, -0.99, 0.13)},
    },
    "palms_down": {
        "left": {"pn": (0.64, 0.48, 0.61), "f": (-0.35, 0.88, -0.33)},
        "right": {"pn": (-0.51, 0.75, 0.43), "f": (0.57, 0.66, -0.48)},
    },
}


def unit(vec):
    v = np.array(vec, float)
    return v / np.linalg.norm(v)


class HandShape:
    """One hand's image landmarks and world landmarks, built from the same 3D hand."""

    def __init__(self, image, world):
        self.image = image
        self.world = world

    def mirrored(self, frame_w=FRAME_W):
        """The same hand in a frame that was not flipped before detection."""
        image = [types.SimpleNamespace(x=float(frame_w - p.x), y=p.y, z=p.z) for p in self.image]
        world = [types.SimpleNamespace(x=-p.x, y=p.y, z=p.z) for p in self.world]
        return HandShape(image, world)


def make_hand(wrist, fingers, palm_normal, right_side=True, width=48.0, palm_ratio=1.0,
              finger=1.1, overrides=None):
    """One hand as MediaPipe reports it: image landmarks plus world landmarks.

    `fingers` and `palm_normal` are the measured 3D directions, with the normal
    pointing out of the palm. `right_side` says which side of the face the hand
    is on, which is what turns the knuckle cross product into a normal out of
    the palm. `palm_ratio` is the palm length as a fraction of its width and
    `finger` scales the finger length past the knuckles.
    """
    f = unit(fingers)
    pn = unit(palm_normal)
    along_palm = np.cross(pn, f) if right_side else -np.cross(pn, f)
    wrist2 = np.array(wrist[:2], float)
    local = {}
    for i, (along, across) in LAYOUT.items():
        reach = along if along <= 1.0 else 1.0 + (along - 1.0) * finger
        local[i] = reach * palm_ratio * width * f + across * width * along_palm
    image = {i: wrist2 + p[:2] for i, p in local.items()}
    for i, xy in (overrides or {}).items():
        image[i] = np.array(xy, float)
    world = {i: p * 0.001 for i, p in local.items()}
    return HandShape(
        [types.SimpleNamespace(x=float(p[0]), y=float(p[1]), z=0.0)
         for _, p in sorted(image.items())],
        [types.SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2]))
         for _, p in sorted(world.items())])


def pose_hands(pose, nose_x=320.0, **kwargs):
    """Two hands, one each side of the face, in one of the measured poses."""
    right = make_hand((nose_x + 135, 445), POSES[pose]["right"]["f"], POSES[pose]["right"]["pn"],
                      right_side=True, **kwargs)
    left = make_hand((nose_x - 135, 445), POSES[pose]["left"]["f"], POSES[pose]["left"]["pn"],
                     right_side=False, **kwargs)
    return [right, left]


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


def hands_from(module, shapes, world=True):
    # The synthetic points are already pixels, so the landmark-to-pixel scale is 1.
    return [module.Hand(s.image, 1.0, 1.0, s.world if world else None) for s in shapes]


def verdict(module, face, shapes, gesture=0.0, m=None, world=True):
    """Run one frame through decide() and return the pose it chose."""
    hands = hands_from(module, shapes, world=world)
    if module is its_giving_v2:
        measures = m if m is not None else {"jaw": face.b("jawOpen"), "z_jaw": 0.0}
        return module.decide(face, hands, None, gesture, measures)[0]
    return module.decide(face, hands, None, gesture)[0]


class DontKnowTest(unittest.TestCase):

    def test_both_palms_up_fires(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(
                    verdict(program, FakeFace(), pose_hands("shrug"), gesture=0.0), "dont_know")

    def test_talking_with_the_hands_does_not_fire(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertIsNone(verdict(program, FakeFace(), pose_hands("talking"), gesture=0.0))
                self.assertEqual(
                    verdict(program, FakeFace(), pose_hands("talking"), gesture=0.5),
                    "talking_to_wall")

    def test_palms_to_the_lens_do_not_fire(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertIsNone(
                    verdict(program, FakeFace(), pose_hands("palms_to_lens"), gesture=0.0))

    def test_palms_down_do_not_fire(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertIsNone(
                    verdict(program, FakeFace(), pose_hands("palms_down"), gesture=0.0))

    def test_one_hand_alone_does_not_fire(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                one = pose_hands("shrug")[:1]
                self.assertIsNone(verdict(program, FakeFace(), one, gesture=0.0))

    def test_without_world_landmarks_there_is_no_shrug(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertIsNone(
                    verdict(program, FakeFace(), pose_hands("shrug"), world=False))

    def test_both_palms_up_beats_talking_to_wall(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(
                    verdict(program, FakeFace(), pose_hands("shrug"), gesture=0.5), "dont_know")

    def test_one_moving_hand_still_talks_to_the_wall(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                one = pose_hands("shrug")[1:]
                self.assertEqual(
                    verdict(program, FakeFace(), one, gesture=0.5), "talking_to_wall")

    def test_mirroring_the_whole_scene_keeps_every_verdict(self):
        """Without the flip, the hand's side and the world cross product both reverse."""
        expected = {"shrug": "dont_know", "talking": None,
                    "palms_to_lens": None, "palms_down": None}
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                face = FakeFace(nose_x=360.0)
                for pose, want in expected.items():
                    hands = pose_hands(pose, nose_x=360.0)
                    self.assertEqual(verdict(program, face, hands), want)
                    self.assertEqual(
                        verdict(program, face.mirrored(), [h.mirrored() for h in hands]), want)

    def test_arm_count_is_modest(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertIn("dont_know", program.POSES)
                self.assertGreaterEqual(program.ARM["dont_know"], 3)
                self.assertLessEqual(program.ARM["dont_know"], 6)


def time_out_hands():
    """One flat hand on top, one vertical underneath."""
    under = make_hand((380, 470), (0, -1, 0), (0.9, 0.0, -0.3), right_side=True,
                      width=40.0, palm_ratio=1.05)
    top = make_hand((330, 400), (1, 0, 0), (0.6, 0.7, 0.4), right_side=True,
                    width=40.0, palm_ratio=1.0)
    return [top, under]


def heart_hands():
    """Index tips together and thumb tips together."""
    left = make_hand((280, 480), (0, -1, 0), (0.9, 0.2, -0.4), right_side=False,
                     width=40.0, palm_ratio=1.05, overrides={8: (310, 380), 4: (315, 420)})
    right = make_hand((360, 480), (0, -1, 0), (-0.9, 0.2, -0.4), right_side=True,
                      width=40.0, palm_ratio=1.05, overrides={8: (330, 380), 4: (325, 420)})
    return [left, right]


def cover_nose_hands():
    """Both palms over the nose and mouth."""
    left = make_hand((280, 380), (0, -1, 0), (0.9, 0.1, 0.3), right_side=False, width=40.0,
                     overrides={0: (280, 400), 5: (295, 375), 9: (280, 370), 13: (265, 375),
                                17: (250, 380)})
    right = make_hand((360, 380), (0, -1, 0), (-0.9, 0.1, 0.3), right_side=True, width=40.0,
                      overrides={0: (360, 400), 5: (345, 375), 9: (360, 370), 13: (375, 375),
                                 17: (390, 380)})
    return [left, right]


def crashing_out_hands():
    """Both hands to the head, for use with the mouth open."""
    left = make_hand((280, 260), (0, -1, 0), (0.8, 0.1, -0.5), right_side=False, width=40.0,
                     overrides={0: (290, 250), 5: (285, 230), 9: (280, 220), 13: (275, 230),
                                17: (270, 250)})
    right = make_hand((360, 260), (0, -1, 0), (-0.8, 0.1, -0.5), right_side=True, width=40.0,
                      overrides={0: (350, 250), 5: (355, 230), 9: (360, 220), 13: (365, 230),
                                 17: (370, 250)})
    return [left, right]


class OtherTwoHandGesturesTest(unittest.TestCase):

    def test_time_out_still_wins(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(verdict(program, FakeFace(), time_out_hands()), "time_out")

    def test_heart_still_wins(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(verdict(program, FakeFace(), heart_hands()), "heart")

    def test_cover_nose_still_wins(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(verdict(program, FakeFace(), cover_nose_hands()), "cover_nose")

    def test_crashing_out_still_wins(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(verdict(program, FakeFace(jaw=0.6), crashing_out_hands(),
                                         m={"jaw": 0.6, "z_jaw": 9.0}), "crashing_out")


class KeyOnlyReactionTest(unittest.TestCase):
    """A key-only reaction has no gesture, so no fixture may select one."""

    def test_no_gesture_returns_a_key_only_reaction(self):
        scenes = {
            "shrug": pose_hands("shrug"),
            "talking": pose_hands("talking"),
            "palms_to_lens": pose_hands("palms_to_lens"),
            "palms_down": pose_hands("palms_down"),
            "time_out": time_out_hands(),
            "heart": heart_hands(),
            "cover_nose": cover_nose_hands(),
            "crashing_out": crashing_out_hands(),
        }
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                for name, hands in scenes.items():
                    with self.subTest(scene=name):
                        self.assertNotIn(verdict(program, FakeFace(), hands, gesture=0.5), KEY_ONLY)
                for face, m in ((FakeFace(), None),
                                (FakeFace(jaw=0.6), {"jaw": 0.6, "z_jaw": 9.0})):
                    self.assertNotIn(verdict(program, face, [], gesture=0.0, m=m), KEY_ONLY)


class PalmNormalTest(unittest.TestCase):

    def test_the_value_comes_from_the_world_landmarks(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                shrug = hands_from(program, pose_hands("shrug"))
                lens = hands_from(program, pose_hands("palms_to_lens"))
                down = hands_from(program, pose_hands("palms_down"))
                for hand in shrug:
                    self.assertLess(program.palm_up_value(hand, 320.0), -0.7)
                    self.assertTrue(program.palm_up(hand, 320.0))
                for hand in lens + down:
                    self.assertGreater(program.palm_up_value(hand, 320.0), -0.4)
                    self.assertFalse(program.palm_up(hand, 320.0))

    def test_no_world_landmarks_means_no_normal(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                hand = hands_from(program, pose_hands("shrug")[:1], world=False)[0]
                self.assertIsNone(hand.normal)
                self.assertIsNone(program.palm_up_value(hand, 320.0))
                self.assertFalse(program.palm_up(hand, 320.0))

    def test_degenerate_world_landmarks_mean_no_normal(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                hand = hands_from(program, pose_hands("shrug")[:1])[0]
                self.assertIsNotNone(hand.normal)
                points = [types.SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(21)]
                self.assertIsNone(program.palm_normal(points))
                self.assertIsNone(program.Hand(points, 1.0, 1.0, points).normal)

    def test_threshold_sits_between_the_poses_and_flat_is_gone(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(program.T["palm_up"], -0.55)
                self.assertFalse(hasattr(program, "PALM_FLAT"))
                self.assertFalse(hasattr(hands_from(program, pose_hands("shrug")[:1])[0], "flat"))

    def test_hud_shows_the_value_and_the_threshold(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                face = FakeFace()
                hands = hands_from(program, pose_hands("shrug"))
                if program is its_giving_v2:
                    raw, d = program.decide(face, hands, None, 0.0, {"jaw": 0.0, "z_jaw": 0.0})
                else:
                    raw, d = program.decide(face, hands, None, 0.0)
                self.assertEqual(raw, "dont_know")
                self.assertEqual(len(d["palm"]), 2)
                frame = np.zeros((480, 640, 3), np.uint8)
                with mock.patch.object(program.cv2, "putText") as put_text:
                    if program is its_giving_v2:
                        program.draw_hud(frame, "dont_know", "dont_know", d, face, hands, None,
                                         program.Baseline())
                    else:
                        program.draw_hud(frame, "dont_know", "dont_know", d, face, hands, None)
                lines = " ".join(call.args[1] for call in put_text.call_args_list)
                self.assertIn("palm ", lines)
                self.assertIn(f"up below {program.T['palm_up']:+.2f}", lines)

    def test_open_and_closed_hands(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                shape = pose_hands("shrug")[0]
                curled = [types.SimpleNamespace(x=p.x, y=p.y, z=p.z) for p in shape.image]
                for tip, knuckle in ((8, 6), (12, 10), (16, 14), (20, 18)):
                    curled[tip] = types.SimpleNamespace(
                        x=curled[knuckle].x, y=curled[knuckle].y, z=0.0)
                self.assertTrue(program.Hand(shape.image, 1.0, 1.0, shape.world).open)
                self.assertFalse(program.Hand(curled, 1.0, 1.0).open)


if __name__ == "__main__":
    unittest.main()

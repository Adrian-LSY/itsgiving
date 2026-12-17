"""Headless regression tests for the preview key bindings.

Run from the repository root:

    python -m unittest discover -s tests -v

Nothing here opens a camera, downloads a model or creates a window: the entry
points are imported only for their constants and pose_for_key().
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import its_giving
import its_giving_v2
from reaction_assets import find_asset_file
from reaction_keys import KEY_ONLY, PREVIEW_KEYS, pose_for_key, show_seconds

PROGRAMS = (its_giving, its_giving_v2)

# The thirteen bindings as they stand; `[` is the only free key left.
EXPECTED_BINDINGS = {
    "time_out": "1", "heart": "2", "cover_nose": "3", "crashing_out": "4",
    "dance": "5", "nose_closed": "6", "flirty": "7", "dont_know": "8",
    "subway_surfers": "9", "open_mouth": "0", "thumbs_up": "-",
    "talking_to_wall": "=", "spin": "]",
}


class PreviewKeys(unittest.TestCase):

    def test_every_pose_keeps_its_existing_key(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(PREVIEW_KEYS, EXPECTED_BINDINGS)
                for pose, key in EXPECTED_BINDINGS.items():
                    self.assertEqual(program.pose_for_key(key, program.POSES), pose)

    def test_both_entry_points_share_one_mapping(self):
        self.assertIs(its_giving.pose_for_key, pose_for_key)
        self.assertIs(its_giving_v2.pose_for_key, pose_for_key)
        self.assertEqual(its_giving.POSES, its_giving_v2.POSES)

    def test_bindings_are_unique_and_name_a_pose(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                keys = list(PREVIEW_KEYS.values())
                self.assertEqual(len(keys), len(set(keys)))
                self.assertLessEqual(set(PREVIEW_KEYS), set(program.POSES))

    def test_key_without_a_binding_does_nothing(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                for key in ("a", "q", "d", "c", " "):
                    self.assertIsNone(program.pose_for_key(key, program.POSES))

    def test_added_pose_does_not_disturb_existing_keys(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                poses = program.POSES + ["thinking"]
                for pose, key in EXPECTED_BINDINGS.items():
                    self.assertEqual(program.pose_for_key(key, poses), pose)
                self.assertIsNone(program.pose_for_key("^", poses))

    def test_removed_pose_leaves_its_key_inert(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                poses = [p for p in program.POSES if p != "heart"]
                self.assertIsNone(program.pose_for_key("2", poses))
                for pose, key in EXPECTED_BINDINGS.items():
                    if pose != "heart":
                        self.assertEqual(program.pose_for_key(key, poses), pose)

    def test_keys_follow_their_pose_when_the_list_is_reordered(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                poses = list(reversed(program.POSES))
                for pose, key in EXPECTED_BINDINGS.items():
                    self.assertEqual(program.pose_for_key(key, poses), pose)

    def test_key_cannot_read_past_the_end_of_the_list(self):
        # A key whose pose is missing used to index POSES by position, which
        # crashed once the list was shorter than the key order.
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                for n in range(len(program.POSES) + 1):
                    poses = program.POSES[:n]
                    for key in EXPECTED_BINDINGS.values():
                        pose = program.pose_for_key(key, poses)
                        self.assertTrue(pose is None or pose in poses)


class KeyOnlyTest(unittest.TestCase):
    """A key-only reaction is in POSES, bound to a key, and has no gesture."""

    def test_subway_surfers_is_key_only_in_both_entry_points(self):
        self.assertIn("subway_surfers", KEY_ONLY)
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertIn("subway_surfers", program.POSES)
                self.assertNotIn("subway_surfers", program.ARM)
                self.assertEqual(program.pose_for_key("9", program.POSES), "subway_surfers")

    def test_every_key_only_reaction_has_an_image(self):
        for pose in KEY_ONLY:
            with self.subTest(pose=pose):
                self.assertIsNotNone(find_asset_file(pose))


class ShowTimeTest(unittest.TestCase):

    def test_a_key_only_clip_plays_its_whole_loop(self):
        self.assertAlmostEqual(show_seconds("subway_surfers", 5000), 5.0)

    def test_a_short_key_only_clip_keeps_the_two_second_minimum(self):
        self.assertAlmostEqual(show_seconds("subway_surfers", 500), 2.0)

    def test_every_other_reaction_gets_two_seconds(self):
        for pose in ("heart", "spin", "talking_to_wall", "dont_know"):
            with self.subTest(pose=pose):
                self.assertAlmostEqual(show_seconds(pose, 5000), 2.0)
                self.assertAlmostEqual(show_seconds(pose, 100), 2.0)

    def test_both_entry_points_use_the_shared_rule(self):
        self.assertIs(its_giving.show_seconds, show_seconds)
        self.assertIs(its_giving_v2.show_seconds, show_seconds)


if __name__ == "__main__":
    unittest.main()

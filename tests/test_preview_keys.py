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

PROGRAMS = (its_giving, its_giving_v2)

# The fourteen bindings as they were before the mapping became explicit.
EXPECTED_BINDINGS = {
    "time_out": "1", "heart": "2", "cover_nose": "3", "crashing_out": "4",
    "dance": "5", "nose_closed": "6", "flirty": "7", "hand_up": "8",
    "tongue_out": "9", "open_mouth": "0", "disgusted": "-",
    "talking_to_wall": "=", "suspicious": "[", "spin": "]",
}


class PreviewKeys(unittest.TestCase):

    def test_every_pose_keeps_its_existing_key(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                self.assertEqual(program.PREVIEW_KEYS, EXPECTED_BINDINGS)
                for pose, key in EXPECTED_BINDINGS.items():
                    self.assertEqual(program.pose_for_key(key), pose)

    def test_both_entry_points_share_one_mapping(self):
        self.assertEqual(its_giving.PREVIEW_KEYS, its_giving_v2.PREVIEW_KEYS)
        self.assertEqual(its_giving.POSES, its_giving_v2.POSES)
        for key in EXPECTED_BINDINGS.values():
            self.assertEqual(its_giving.pose_for_key(key), its_giving_v2.pose_for_key(key))

    def test_bindings_are_unique_and_name_a_pose(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                keys = list(program.PREVIEW_KEYS.values())
                self.assertEqual(len(keys), len(set(keys)))
                self.assertLessEqual(set(program.PREVIEW_KEYS), set(program.POSES))

    def test_key_without_a_binding_does_nothing(self):
        for program in PROGRAMS:
            with self.subTest(program=program.__name__):
                for key in ("a", "q", "d", "c", " "):
                    self.assertIsNone(program.pose_for_key(key))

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


if __name__ == "__main__":
    unittest.main()

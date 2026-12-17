"""Headless regression tests for reaction asset lookup and loading.

Run from the repository root:  python -m unittest discover -v
Everything here generates its own images in a temporary directory; no webcam,
virtual camera, MediaPipe model or bundled asset is touched.
"""
import io
import os
import sys
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import reaction_assets  # noqa: E402
from reaction_assets import find_asset_file, load_asset, load_assets  # noqa: E402

POSES = ["heart", "spin"]


def save_png(path, colour=(0, 0, 255, 255), size=(12, 8)):
    image = Image.new("RGBA", size, colour)
    if path.lower().endswith((".jpg", ".jpeg")):
        image = image.convert("RGB")
    image.save(path)


def save_gif(path, colours, durations, size=(20, 10)):
    """Animated GIF: a transparent border around an opaque block, one colour per frame."""
    frames = []
    for colour in colours:
        frame = Image.new("RGBA", size, (0, 0, 0, 0))
        pixels = frame.load()
        for x in range(5, 15):
            for y in range(2, 8):
                pixels[x, y] = colour + (255,)
        frames.append(frame)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, disposal=2)


class AssetLookupTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

    def touch(self, name, colour=(0, 0, 255, 255)):
        path = os.path.join(self.dir, name)
        save_png(path, colour)
        return path

    def age(self, path, seconds):
        """Make a file older than its neighbours, simulating a bundled asset."""
        stamp = 1_600_000_000 + seconds
        os.utime(path, ns=(stamp * 10 ** 9, stamp * 10 ** 9))

    def test_exact_stem_beats_prefixed_name(self):
        bundled = self.touch("heart.jpeg")
        self.age(bundled, 0)
        prefixed = self.touch("2019_heart.png")
        self.age(prefixed, 600)  # newer, and a preferred extension, yet still not chosen
        self.assertEqual(find_asset_file("heart", self.dir), bundled)

    def test_dropped_png_replaces_bundled_jpeg(self):
        bundled = self.touch("heart.jpeg", (0, 0, 255, 255))
        self.age(bundled, 0)
        dropped = self.touch("heart.png", (0, 255, 0, 255))
        self.age(dropped, 600)
        self.assertEqual(find_asset_file("heart", self.dir), dropped)
        with redirect_stdout(io.StringIO()):
            asset = load_asset("heart", self.dir)
        # The dropped file is the one on screen: green in BGRA, not red.
        self.assertEqual(tuple(asset.frames[0][4, 4][:3]), (0, 255, 0))

    def test_equal_modification_times_prefer_png(self):
        jpeg = self.touch("heart.jpeg")
        png = self.touch("heart.png")
        stamp = 1_700_000_000 * 10 ** 9
        os.utime(jpeg, ns=(stamp, stamp))
        os.utime(png, ns=(stamp, stamp))
        self.assertEqual(find_asset_file("heart", self.dir), png)

    def test_prefixed_name_is_used_when_no_exact_name_exists(self):
        prefixed = self.touch("2019_heart.jpeg")
        self.touch("2019_spin.png")  # a different pose must not interfere
        self.assertEqual(find_asset_file("heart", self.dir), prefixed)
        self.assertIsNone(find_asset_file("suspicious", self.dir))

    def test_other_extensions_directories_and_poses_are_ignored(self):
        heart = self.touch("heart.jpeg")
        with open(os.path.join(self.dir, "heart.txt"), "w") as fh:
            fh.write("not an image")
        with open(os.path.join(self.dir, "heart"), "w") as fh:
            fh.write("no extension")
        os.mkdir(os.path.join(self.dir, "heart.png"))
        self.touch("heartbeating.png")
        self.touch("heart_beating.png")
        self.assertEqual(find_asset_file("heart", self.dir), heart)

    def test_uppercase_extension_still_counts(self):
        path = self.touch("heart.PNG")
        self.assertEqual(find_asset_file("heart", self.dir), path)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(len(load_asset("heart", self.dir).frames), 1)

    def test_no_assets_directory_is_all_placeholders(self):
        out = io.StringIO()
        with redirect_stdout(out):
            assets = load_assets(POSES, os.path.join(self.dir, "absent"))
        self.assertEqual(sorted(assets), sorted(POSES))
        for pose in POSES:
            self.assertEqual(len(assets[pose].frames), 1)
            self.assertIn(f"{pose}", out.getvalue())
        self.assertEqual(out.getvalue().count("missing -> placeholder"), len(POSES))

    def test_missing_pose_falls_back_to_placeholder(self):
        out = io.StringIO()
        with redirect_stdout(out):
            asset = load_asset("heart", self.dir)
        self.assertEqual(len(asset.frames), 1)
        self.assertEqual(asset.frames[0].shape, (300, 300, 4))
        self.assertIn("heart", out.getvalue())
        self.assertIn("placeholder", out.getvalue())


class AssetLoadTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.addCleanup(self._tmp.cleanup)

    def load(self, pose="heart"):
        out = io.StringIO()
        with redirect_stdout(out):
            asset = load_asset(pose, self.dir)
        return asset, out.getvalue()

    def test_animated_gif_keeps_per_frame_durations(self):
        path = os.path.join(self.dir, "heart.gif")
        save_gif(path, [(255, 0, 0), (0, 255, 0), (0, 0, 255)], [40, 120, 200])
        asset, out = self.load()
        self.assertEqual(asset.durations, [40, 120, 200])
        self.assertEqual(asset.total, 360)
        self.assertEqual(len(asset.frames), 3)
        self.assertIn("heart.gif", out)
        self.assertIn("3 frames", out)

    def test_animated_gif_frame_timing_follows_the_file(self):
        path = os.path.join(self.dir, "heart.gif")
        save_gif(path, [(255, 0, 0), (0, 255, 0), (0, 0, 255)], [40, 120, 200])
        asset, _ = self.load()
        self.assertEqual([asset.frame_at(ms) for ms in (0, 39)], [0, 0])
        self.assertEqual([asset.frame_at(ms) for ms in (40, 159)], [1, 1])
        self.assertEqual([asset.frame_at(ms) for ms in (160, 359)], [2, 2])
        self.assertEqual(asset.frame_at(360), 0)
        self.assertEqual(asset.frame_at(400), 1)

    def test_animated_gif_keeps_transparency_and_frame_colours(self):
        path = os.path.join(self.dir, "heart.gif")
        save_gif(path, [(255, 0, 0), (0, 255, 0)], [100, 100])
        asset, _ = self.load()
        for frame, bgr in zip(asset.frames, [(0, 0, 255), (0, 255, 0)]):
            self.assertEqual(frame.shape[2], 4)
            self.assertEqual(int(frame[0, 0, 3]), 0)  # transparent border stays transparent
            self.assertEqual(int(frame[4, 9, 3]), 255)
            self.assertEqual(tuple(int(v) for v in frame[4, 9, :3]), bgr)

    def test_gif_frame_duration_is_never_zero(self):
        path = os.path.join(self.dir, "heart.gif")
        save_gif(path, [(255, 0, 0), (0, 0, 255)], [0, 120])
        asset, _ = self.load()
        self.assertEqual(asset.durations, [reaction_assets.MIN_FRAME_MS, 120])
        self.assertGreater(asset.total, 0)

    def test_unreadable_gif_falls_back_to_placeholder(self):
        path = os.path.join(self.dir, "heart.gif")
        with open(path, "wb") as fh:
            fh.write(b"GIF89a" + b"\x00" * 40)
        asset, out = self.load()
        self.assertEqual(len(asset.frames), 1)
        self.assertEqual(asset.frames[0].shape, (300, 300, 4))
        self.assertEqual(asset.total, reaction_assets.DEFAULT_FRAME_MS)
        self.assertIn("could not read heart.gif", out)
        self.assertIn("placeholder", out)

    def test_empty_gif_falls_back_to_placeholder(self):
        path = os.path.join(self.dir, "heart.gif")
        open(path, "wb").close()
        asset, out = self.load()
        self.assertEqual(len(asset.frames), 1)
        self.assertIn("could not read heart.gif", out)

    def test_unreadable_still_falls_back_to_placeholder(self):
        path = os.path.join(self.dir, "heart.jpg")
        with open(path, "wb") as fh:
            fh.write(b"not an image")
        asset, out = self.load()
        self.assertEqual(len(asset.frames), 1)
        self.assertIn("could not read heart.jpg", out)
        self.assertIn("placeholder", out)

    def test_still_png_keeps_alpha(self):
        path = os.path.join(self.dir, "heart.png")
        Image.new("RGBA", (16, 16), (10, 20, 30, 0)).save(path)
        asset, out = self.load()
        self.assertEqual(len(asset.frames), 1)
        self.assertEqual(asset.frames[0].shape[2], 4)
        self.assertEqual(int(asset.frames[0][0, 0, 3]), 0)
        self.assertIn("1 frame", out)

    def test_ctrl_c_is_not_swallowed(self):
        """Only decoding failures are caught; an interrupt must still stop the run."""
        original = reaction_assets._load_gif

        def interrupted(path):
            raise KeyboardInterrupt

        reaction_assets._load_gif = interrupted
        self.addCleanup(setattr, reaction_assets, "_load_gif", original)
        path = os.path.join(self.dir, "heart.gif")
        save_gif(path, [(255, 0, 0)], [100])
        with self.assertRaises(KeyboardInterrupt):
            with redirect_stdout(io.StringIO()):
                load_asset("heart", self.dir)


class EntryPointTest(unittest.TestCase):
    def test_both_scripts_use_the_shared_loader(self):
        for name in ("its_giving", "its_giving_v2"):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    module = __import__(name)
            except ImportError as exc:  # dependencies not installed in this environment
                self.skipTest(f"cannot import {name}: {exc}")
            self.assertIs(module.load_assets, reaction_assets.load_assets)


if __name__ == "__main__":
    unittest.main()

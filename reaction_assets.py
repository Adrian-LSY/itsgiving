"""Reaction image lookup and decoding, shared by both entry points.

Naming rules
------------
A file in ``assets/`` belongs to a pose when its filename stem is either the
pose ID (``heart.png``) or ends in ``_`` plus the pose ID (``2019_heart.png``).
Exact stems always win over prefixed ones, so a stray ``2019_heart.png`` never
shadows the file you named after the pose.

When more than one candidate exists in the winning group, the most recently
modified file wins: dropping ``heart.png`` beside the bundled ``heart.jpeg``
selects the PNG, whichever extension you arrived with. If the modification
times are equal, which is what a fresh checkout gives you, the extension order
``.png``, ``.gif``, ``.jpg``, ``.jpeg`` decides, so the README's ``heart.png``
swap holds on filesystems with coarse timestamps. Filenames break any
remaining tie, and the choice is the same on every run.

Loading
-------
Animated GIF frame durations are read from the file and kept per frame; a
missing duration defaults to 100 ms. Durations below 20 ms are raised to 20 ms.
Transparency is kept for both GIFs and stills. A file that cannot be decoded
prints one line and falls back to the red placeholder instead of raising, so a
broken meme cannot stop the camera from starting.
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(HERE, "assets")

EXTENSIONS = (".gif", ".png", ".jpg", ".jpeg")
EXTENSION_RANK = {".png": 0, ".gif": 1, ".jpg": 2, ".jpeg": 3}
MIN_FRAME_MS = 20
DEFAULT_FRAME_MS = 100


class Asset:
    """One reaction: a list of BGRA frames plus per-frame durations (ms) for GIFs."""

    def __init__(self, frames, durations):
        self.frames = frames
        self.durations = durations
        self.cum = np.cumsum(durations)
        self.total = int(self.cum[-1])
        h, w = frames[0].shape[:2]
        self.aspect = w / h
        self._cache = {}

    def frame_at(self, ms):
        if len(self.frames) == 1:
            return 0
        return min(int(np.searchsorted(self.cum, ms % self.total, side="right")), len(self.frames) - 1)

    def scaled(self, idx, height):
        key = (idx, height)
        if key not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            w = max(1, int(round(height * self.aspect)))
            self._cache[key] = cv2.resize(self.frames[idx], (w, height), interpolation=cv2.INTER_AREA)
        return self._cache[key]


def to_bgra(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    if img.shape[2] == 4:
        return img
    raise ValueError(f"unsupported channel count {img.shape[2]}")


def placeholder(label):
    img = np.zeros((300, 300, 4), np.uint8)
    cv2.circle(img, (150, 150), 140, (0, 0, 255, 220), -1)
    cv2.putText(img, label, (12, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255, 255), 2)
    return Asset([img], [DEFAULT_FRAME_MS])


def _candidates(pose, assets_dir):
    """Split the pose's files into exact stem matches and ``*_pose`` matches."""
    exact, prefixed = [], []
    try:
        names = os.listdir(assets_dir)
    except OSError:
        return exact, prefixed
    for name in names:
        stem, ext = os.path.splitext(name)
        if ext.lower() not in EXTENSIONS:
            continue
        path = os.path.join(assets_dir, name)
        if not os.path.isfile(path):
            continue
        if stem == pose:
            exact.append(path)
        elif stem.endswith("_" + pose):
            prefixed.append(path)
    return exact, prefixed


def _rank(path):
    """Most recently modified first, then the documented extension order, then name."""
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        mtime = 0
    ext = os.path.splitext(path)[1].lower()
    return (-mtime, EXTENSION_RANK.get(ext, len(EXTENSION_RANK)), os.path.basename(path))


def find_asset_file(pose, assets_dir=None):
    """Path of the file that should supply this pose, or None if there is none."""
    exact, prefixed = _candidates(pose, assets_dir or ASSETS_DIR)
    for group in (exact, prefixed):
        if group:
            return sorted(group, key=_rank)[0]
    return None


def _duration_ms(info):
    try:
        ms = int(info.get("duration", DEFAULT_FRAME_MS))
    except (TypeError, ValueError):
        ms = DEFAULT_FRAME_MS
    return max(MIN_FRAME_MS, ms)


def _load_gif(path):
    from PIL import Image, ImageSequence

    frames, durations = [], []
    with Image.open(path) as im:
        for frame in ImageSequence.Iterator(im):
            rgba = np.asarray(frame.convert("RGBA"), dtype=np.uint8)
            frames.append(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
            durations.append(_duration_ms(frame.info))
    return frames, durations


def _load_still(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("OpenCV could not decode it")
    return [to_bgra(img)], [DEFAULT_FRAME_MS]


def _describe_error(exc):
    text = str(exc).strip().splitlines()
    return f"{type(exc).__name__}: {text[0]}" if text else type(exc).__name__


def load_asset(pose, assets_dir=None):
    """Load one pose, falling back to the placeholder for anything unreadable."""
    path = find_asset_file(pose, assets_dir)
    if path is None:
        print(f"  {pose:16s} missing -> placeholder")
        return placeholder(pose)
    name = os.path.basename(path)
    try:
        if name.lower().endswith(".gif"):
            frames, durations = _load_gif(path)
        else:
            frames, durations = _load_still(path)
    except Exception as exc:  # noqa: BLE001 - a broken meme must not stop the camera
        print(f"  {pose:16s} could not read {name} ({_describe_error(exc)}) -> placeholder")
        return placeholder(pose)
    if not frames:
        print(f"  {pose:16s} could not read {name} (no frames) -> placeholder")
        return placeholder(pose)
    print(f"  {pose:16s} {name}  ({len(frames)} frame{'s' if len(frames) > 1 else ''})")
    return Asset(frames, durations)


def load_assets(poses, assets_dir=None):
    """Load every pose in order, printing one line each. Never raises."""
    print("Assets:")
    return {pose: load_asset(pose, assets_dir) for pose in poses}

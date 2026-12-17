#!/usr/bin/env python3
"""
its_giving_v2.py — meme reactions on top of your face, live in Zoom / Meet.

Same as its_giving.py, but expression thresholds are measured in standard
deviations above your own resting face rather than against fixed constants.
Seven seconds of calibration; see README.md.

  python its_giving_v2.py --calibrate
  python its_giving_v2.py [--camera 1] [--no-vcam] [--size 640x480] [--no-flip]

Keys:  q quit   d toggle HUD   c recalibrate   1-9 0 - = ] force-show a pose
"""
import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from meme_placement import place_meme
from reaction_assets import load_assets
from reaction_keys import KEY_ONLY, pose_for_key, show_seconds

POSES = ["time_out", "heart", "cover_nose", "crashing_out", "dance", "nose_closed", "flirty", "dont_know",
         "open_mouth", "talking_to_wall", "spin", "thumbs_up", "subway_surfers"]

# subway_surfers is key-only: KEY_ONLY in reaction_keys.py, so it needs no
# decide() branch and no ARM entry, and no gesture can bring it up.

HOLD_FRAMES = 10
ARM = {
    "spin": 15, "talking_to_wall": 6, "dance": 6, "crashing_out": 4, "dont_know": 4,
    "thumbs_up": 4, "open_mouth": 4,
}

Z = dict(
    jaw_open=6.0,
    scream_jaw=3.5,
)
FLOOR = dict(
    jaw_open=0.30,
    scream_jaw=0.18,
)
T = dict(
    palm_up=-0.55,
    gesture=0.035,
    gesture_score=0.6,
)

CALIB_FILE = "calibration.json"
CALIB_SECONDS = 7.0
CALIB_WARMUP = 1.5
CALIB_MIN_SAMPLES = 30
SIGMA_FLOOR = 0.015
SIGMA_CEIL = 0.080
CALIB_VERSION = 1

GENERIC_SIGMA = 0.035
GENERIC_MEAN = {
    "jawOpen": 0.08,
}

MODELS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "gesture_recognizer.task": "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
}
HERE = os.path.dirname(os.path.abspath(__file__))
SIZE_RE = re.compile(r"^(\d+)\s*[xX]\s*(\d+)$")


class Shutdown:
    """Everything startup opens, released once and newest first, however it ends."""

    def __init__(self):
        self._resources = []

    def own(self, resource, method="close"):
        """Track an opened resource and hand it back, so calls can be wrapped inline."""
        if resource is not None:
            self._resources.append((resource, method))
        return resource

    def close(self):
        while self._resources:
            resource, method = self._resources.pop()
            closer = getattr(resource, method, None) or getattr(resource, "release", None)
            if closer is not None:
                try:
                    closer()
                except Exception:
                    pass


def size_arg(value):
    """Parse a WIDTHxHEIGHT capture size, refusing malformed and non-positive ones."""
    match = SIZE_RE.match(value.strip())
    if match is None:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT such as 1280x720, got {value!r}")
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError(f"width and height must be positive, got {value!r}")
    return width, height


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0, help="webcam index (try 1 if 0 is your iPhone)")
    ap.add_argument("--calibrate", action="store_true", help="learn your neutral face, save it, and exit")
    ap.add_argument("--no-calibration", action="store_true", help="ignore calibration.json; use the generic baseline")
    ap.add_argument("--no-vcam", action="store_true", help="preview only; don't start the virtual camera")
    ap.add_argument("--skip-check", action="store_true", help="skip the MediaPipe startup check")
    ap.add_argument("--size", type=size_arg, default=(1280, 720), metavar="WxH",
                    help="capture size, e.g. 1280x720 or 640x480 (lower = faster)")
    ap.add_argument("--no-flip", action="store_true", help="don't mirror the image")
    return ap.parse_args(argv)


def open_camera(index, size):
    """Open the webcam and ask for the requested capture size."""
    cap = cv2.VideoCapture(index)
    try:
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    except Exception:
        cap.release()
        raise
    return cap


def startup_frame(cap, attempts=5):
    """Read up to `attempts` warm-up frames; return the last one, or None if a read fails."""
    frame = None
    for _ in range(attempts):
        ok, grabbed = cap.read()
        if not ok:
            return None
        frame = grabbed
    return frame


def open_virtual_camera(width, height):
    """Start the virtual camera, or fall back to preview-only when it will not open."""
    try:
        import pyvirtualcam
        vcam = pyvirtualcam.Camera(width=width, height=height, fps=30, fmt=pyvirtualcam.PixelFormat.BGR)
    except Exception as e:
        print(f"Virtual camera unavailable ({e}). Preview-only.")
        return None
    print(f"Virtual camera: '{vcam.device}'  <- pick this camera in Zoom / Meet")
    return vcam


def ensure_models():
    mdir = os.path.join(HERE, "models")
    os.makedirs(mdir, exist_ok=True)
    paths = {}
    for name, url in MODELS.items():
        path = os.path.join(mdir, name)
        if not os.path.exists(path):
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(url, path)
        paths[name] = path
    return paths


def preflight(face_path, gesture_path):
    """Check the face and hand detectors in a subprocess so a native abort stays isolated."""
    code = (
        "import sys\n"
        "from mediapipe.tasks import python as t\n"
        "from mediapipe.tasks.python import vision\n"
        "vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(\n"
        "    base_options=t.BaseOptions(model_asset_path=sys.argv[1]),\n"
        "    running_mode=vision.RunningMode.VIDEO, num_faces=1,\n"
        "    output_face_blendshapes=True)).close()\n"
        "vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(\n"
        "    base_options=t.BaseOptions(model_asset_path=sys.argv[2]),\n"
        "    running_mode=vision.RunningMode.VIDEO, num_hands=2)).close()\n"
    )
    proc = subprocess.run([sys.executable, "-c", code, face_path, gesture_path],
                          capture_output=True, text=True)
    if proc.returncode == 0:
        return
    err = (proc.stderr or "") + (proc.stdout or "")
    print(f"\nMediaPipe cannot start a detector here (python {platform.python_version()}, "
          f"mediapipe {getattr(mp, '__version__', '?')}, exit {proc.returncode}).\n")
    if err.strip():
        print(err.strip()[-1500:])
    print("Check the active environment and reinstall the pinned requirements:\n"
          "  uv pip install -r requirements.txt")
    sys.exit(1)


def build_detectors(model_paths, track=lambda detector: detector):
    """Open each detector, handing it to `track` as soon as it exists so a later failure closes it."""
    face = track(vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_paths["face_landmarker.task"]),
        running_mode=vision.RunningMode.VIDEO, num_faces=1, output_face_blendshapes=True)))
    hand = track(vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_paths["gesture_recognizer.task"]),
        running_mode=vision.RunningMode.VIDEO, num_hands=2)))
    pose = track(vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_paths["pose_landmarker_lite.task"]),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)))
    return face, hand, pose


class Clock:
    """Strictly increasing timestamps for the life of a detector, recalibrations included."""

    def __init__(self):
        self.t0, self.last = time.monotonic(), -1

    def next(self):
        self.last = max(int((time.monotonic() - self.t0) * 1000), self.last + 1)
        return self.last


def _channels(raw, positive=False):
    """A dict of usable channel numbers, or None if any entry cannot be used.

    Means must be finite; standard deviations must also be finite and above
    zero, because a zero sigma would turn any expression into infinity.
    """
    if not isinstance(raw, dict):
        return None
    out = {}
    for name, value in raw.items():
        if not isinstance(name, str) or isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            value = float(value)
        except OverflowError:
            return None
        if not math.isfinite(value) or (positive and value <= 0):
            return None
        out[name] = value
    return out


class Baseline:
    """Your resting face: a mean and a wobble for every channel."""

    def __init__(self, mean=None, sigma=None, samples=0, made=None):
        self.mean = mean or {}
        self.sigma = sigma or {}
        self.samples = samples
        self.made = made
        self.generic = not self.mean

    def z(self, name, value):
        """How far above your neutral this channel is, in standard deviations."""
        if self.generic:
            return (value - GENERIC_MEAN.get(name, 0.02)) / GENERIC_SIGMA
        m = self.mean.get(name)
        if m is None:
            return (value - GENERIC_MEAN.get(name, 0.02)) / GENERIC_SIGMA
        return (value - m) / self.sigma.get(name, SIGMA_CEIL)

    def save(self, path):
        """Write through a temporary file and rename it into place.

        A save that fails at any point leaves the previous calibration on disk
        untouched, rather than truncating it and stopping halfway.
        """
        payload = {"version": CALIB_VERSION, "made": self.made, "samples": self.samples,
                   "mean": self.mean, "sigma": self.sigma}
        directory = os.path.dirname(os.path.abspath(path))
        fd, tmp = tempfile.mkstemp(prefix=".calibration-", suffix=".json", dir=directory)
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(payload, fh, indent=1, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @staticmethod
    def load(path):
        """Read a saved calibration, falling back to the generic one when unusable.

        Anything that is not a version 1 file with finite means and positive
        standard deviations is treated as absent, so a damaged or hand-edited
        file cannot take the whole program down.
        """
        try:
            with open(path) as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return Baseline()
        if not isinstance(data, dict):
            return Baseline()
        version = data.get("version")
        if isinstance(version, bool) or not isinstance(version, (int, float)) \
                or version != CALIB_VERSION:
            return Baseline()
        mean = _channels(data.get("mean"))
        sigma = _channels(data.get("sigma", {}), positive=True)
        if not mean or sigma is None or any(name not in sigma for name in mean):
            return Baseline()
        samples = data.get("samples", 0)
        if not isinstance(samples, int) or isinstance(samples, bool) or samples < 0:
            samples = 0
        made = data.get("made")
        return Baseline(mean, sigma, samples, made if isinstance(made, str) else None)


class Collector:
    """Running mean and standard deviation per channel, over the calibration window."""

    def __init__(self):
        self.n, self.s, self.ss = 0, {}, {}

    def add(self, face):
        self.n += 1
        for name, v in face.bs.items():
            self.s[name] = self.s.get(name, 0.0) + v
            self.ss[name] = self.ss.get(name, 0.0) + v * v

    def finish(self):
        mean, sigma = {}, {}
        for name, total in self.s.items():
            m = total / self.n
            var = max(self.ss[name] / self.n - m * m, 0.0)
            mean[name] = round(m, 5)
            sigma[name] = round(min(max(var ** 0.5, SIGMA_FLOOR), SIGMA_CEIL), 5)
        return Baseline(mean, sigma, self.n, time.strftime("%Y-%m-%d %H:%M"))


def calibration_warnings(base):
    """Catch the two ways a calibration goes wrong: mid-expression, or fidgeting."""
    out = []
    if base.mean.get("jawOpen", 0) > 0.30:
        out.append("your mouth looks like it was open — don't talk during calibration")
    if max(base.mean.get("noseSneerLeft", 0), base.mean.get("noseSneerRight", 0)) > 0.15:
        out.append("your nose was scrunched — hold a bored face, not a reaction")
    if max(base.mean.get("browInnerUp", 0), base.mean.get("browOuterUpLeft", 0)) > 0.35:
        out.append("your eyebrows were up — relax them")
    pinned = sum(1 for k, v in base.sigma.items() if v >= SIGMA_CEIL)
    if pinned > 12:
        out.append("you moved a lot — sit still and try again for a tighter baseline")
    return out


def run_calibration(cap, face_det, clock, args, W, H, window):
    """Watch a bored face for CALIB_SECONDS and learn what its channels rest at."""
    print(f"\nCalibrating for {CALIB_SECONDS:.0f}s. Sit how you normally sit, look at the "
          "camera, hold a bored face.\nBlinking is fine. Don't talk, smile or raise your eyebrows.")
    col, start, seen_face = Collector(), time.monotonic(), 0
    while True:
        elapsed = time.monotonic() - start
        if elapsed > CALIB_SECONDS:
            break
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[0] != H or frame.shape[1] != W:
            frame = cv2.resize(frame, (W, H))
        if not args.no_flip:
            frame = cv2.flip(frame, 1)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        fr = face_det.detect_for_video(mp_img, clock.next())
        face = Face(fr.face_landmarks[0], fr.face_blendshapes[0] if fr.face_blendshapes else None, W, H) \
            if fr.face_landmarks else None
        if face is not None:
            seen_face += 1
            if elapsed > CALIB_WARMUP and face.bs:
                col.add(face)
        draw_calibration(frame, elapsed, col.n, face)
        cv2.imshow(window, frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            print("Calibration cancelled.")
            return None

    if col.n < CALIB_MIN_SAMPLES:
        print(f"Calibration failed: only {col.n} usable frames"
              f"{' — your face was never detected' if not seen_face else ''}.\n"
              "  - light your face from the front, sit head-and-shoulders in frame, and try again")
        return None
    base = col.finish()
    print(f"Calibrated on {base.samples} frames. Your neutral face:")
    for name in ("jawOpen", "noseSneerLeft", "browDownLeft", "mouthFrownLeft", "eyeSquintLeft"):
        if name in base.mean:
            print(f"  {name:16s} {base.mean[name]:.3f} ± {base.sigma[name]:.3f}")
    for w in calibration_warnings(base):
        print(f"  ! {w}")
    return base


def draw_calibration(img, elapsed, samples, face):
    H, W = img.shape[:2]
    left = max(0.0, CALIB_SECONDS - elapsed)
    cv2.rectangle(img, (0, 0), (W, 96), (0, 0, 0), -1)
    cv2.putText(img, "CALIBRATING - hold a bored face", (16, 34), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)
    cv2.putText(img, f"{left:0.1f}s   {samples} frames" + ("" if face is not None else "   NO FACE"),
                (16, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255) if face is not None else (0, 140, 255), 2)
    done = int(W * min(elapsed / CALIB_SECONDS, 1.0))
    cv2.rectangle(img, (0, 84), (done, 96), (0, 220, 0), -1)
    if face is not None:
        x0, y0, x1, y1 = face.box
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 220, 0), 1)


def overlay(frame, sprite, x, y):
    """Alpha-composite BGRA sprite onto BGR frame at top-left (x, y), clipped to the frame."""
    H, W = frame.shape[:2]
    h, w = sprite.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return frame
    s = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[:, :, 3:4].astype(np.float32) / 255.0
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (a * s[:, :, :3] + (1 - a) * roi).astype(np.uint8)
    return frame


def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


class Face:
    def __init__(self, lms, blendshapes, W, H):
        p = np.array([[l.x * W, l.y * H] for l in lms], np.float32)
        self.pts = p
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        self.box = (int(x0), int(y0), int(x1), int(y1))
        self.w, self.h = float(x1 - x0), float(y1 - y0)
        self.center = ((x0 + x1) / 2, (y0 + y1) / 2)
        self.nose, self.chin, self.top = p[1], p[152], p[10]
        # 105 and 334 are the upper eyebrow points; their average is the brow line
        # the meme sits above.
        self.brow = (p[105] + p[334]) / 2
        self.mouth = (p[13] + p[14]) / 2
        self.eye_y = float((p[33][1] + p[263][1]) / 2)
        self.bs = {c.category_name: c.score for c in (blendshapes or [])}

    def b(self, name):
        return self.bs.get(name, 0.0)


class Hand:
    def __init__(self, lms, W, H, world=None, gesture="None", gesture_score=0.0):
        p = np.array([[l.x * W, l.y * H] for l in lms], np.float32)
        self.palm = p[[0, 5, 9, 13, 17]].mean(0)
        self.thumb, self.index, self.middle = p[4], p[8], p[12]
        d = p[9] - p[0]
        self.horizontal = abs(d[0]) > 1.5 * abs(d[1])
        self.vertical = abs(d[1]) > 1.5 * abs(d[0])
        ext = [dist(p[0], p[t]) > 1.2 * dist(p[0], p[t - 2]) for t in (8, 12, 16, 20)]
        self.open = sum(ext) >= 3
        # Square to the palm in 3D; None when the detector gave no world
        # landmarks, which leaves this hand unable to shrug. See palm_up().
        self.normal = palm_normal(world)
        # The trained gesture the recogniser named for this hand, and its score.
        self.gesture, self.gesture_score = gesture, gesture_score


def palm_normal(world):
    """Unit normal of the palm plane from world landmarks, or None if unusable.

    MediaPipe's world landmarks are metres with x to the right, y down and z
    away from the lens, so the cross product of the wrist-to-index-knuckle and
    wrist-to-little-knuckle vectors is square to the palm. It points out of the
    palm for a hand on the left of the face and into it for one on the right;
    the caller's side of the face turns it round. Landmarks too close together
    to give a direction, which a poor detection can produce, give None.
    """
    if world is None:
        return None
    w = np.array([[p.x, p.y, p.z] for p in world], np.float32)
    n = np.cross(w[5] - w[0], w[17] - w[0])
    length = float(np.linalg.norm(n))
    return n / length if length > 1e-9 else None


def palm_up_value(hand, centre_x):
    """How far the palm faces down: the y of the normal out of the palm.

    Image y points down, so a negative value means the palm faces up. Passing
    the hand's side of the face flips the normal to point out of the palm: a
    hand left of the centre line keeps it, one right of it gets the opposite.
    Mirroring the frame, which --no-flip skips, reverses the side and the cross
    product together, so this value comes out the same either way. None when
    the hand has no usable world landmarks.
    """
    if hand.normal is None:
        return None
    return float(hand.normal[1]) if hand.palm[0] < centre_x else -float(hand.normal[1])


def palm_up(hand, centre_x):
    """True when the hand lies flat with its palm to the sky, as in a shrug.

    Measured on real poses, for the worse hand of the two, 5th to 95th
    percentile: shrugs -0.82 to -0.69, talking with the hands -0.46 to -0.12,
    palms to the lens -0.08 to 0.17, palms down 0.53 to 0.80. The threshold
    sits in the gap, at T["palm_up"].
    """
    value = palm_up_value(hand, centre_x)
    return value is not None and value < T["palm_up"]


def hands_from_result(result, W, H):
    """Build a Hand per detected hand, with its world landmarks and named gesture."""
    world = getattr(result, "hand_world_landmarks", None) or []
    gestures = getattr(result, "gestures", None) or []
    hands = []
    for i, lms in enumerate(result.hand_landmarks):
        top = gestures[i][0] if i < len(gestures) and gestures[i] else None
        hands.append(Hand(lms, W, H,
                          world[i] if i < len(world) else None,
                          top.category_name if top is not None else "None",
                          top.score if top is not None else 0.0))
    return hands


class Body:
    """Upper-body pose: shoulders 11/12, elbows 13/14, wrists 15/16."""

    def __init__(self, lms, W, H):
        p = np.array([[l.x * W, l.y * H] for l in lms], np.float32)
        self.shoulders, self.elbows, self.wrists = p[[11, 12]], p[[13, 14]], p[[15, 16]]
        vis = [getattr(lms[i], "visibility", 1.0) for i in (11, 12, 13, 14)]
        self.seen = min(vis) > 0.5
        shoulder_y = float(self.shoulders[:, 1].mean())
        self.elbows_up = self.seen and bool((self.elbows[:, 1] < shoulder_y).all())


class Motion:
    """Smoothed hand speed across frames, in face-widths per frame.

    Each hand's speed is how far it moved from the nearest palm in the frame
    before. The value returned is the smoothed speed of the slower of the two
    hands, and zero unless two hands are in frame and both were tracked from
    the frame before, which is what makes talking_to_wall need both hands
    moving. `speeds` keeps the two per-hand values for the HUD, with None for
    a hand that was not tracked.
    """

    def __init__(self):
        self.prev, self.energy, self.speeds, self.fw = [], 0.0, [], 200.0

    def update(self, hands, face):
        if face is not None:
            self.fw = max(face.w, 1.0)
        cur = [h.palm for h in hands]
        if len(cur) >= 2 and len(self.prev) >= 2:
            speeds = [min(dist(c, p) for p in self.prev) / self.fw for c in cur]
            # A hand that jumped more than a face width was found again, not tracked.
            speeds = [s if s < 1.0 else None for s in speeds]
        else:
            speeds = [None] * len(cur)
        self.speeds = speeds
        slowest = min(speeds) if speeds and all(s is not None for s in speeds) else 0.0
        self.energy = 0.8 * self.energy + 0.2 * slowest
        self.prev = cur
        return self.energy


def measure(face, base):
    """Every expression channel still in use, raw and in sigma above your own neutral."""
    return {
        "jaw": face.b("jawOpen"), "z_jaw": base.z("jawOpen", face.b("jawOpen")),
    }


def over(key, m, zkey, rawkey):
    """Sigma above your neutral AND a raw floor, so a tiny sigma can't become a hair trigger."""
    return m[zkey] >= Z[key] and m[rawkey] >= FLOOR[key]


def decide(face, hands, body, gesture, m):
    """Return (pose or None, debug dict)."""
    d = {"hands": len(hands)}
    if face is None:
        gone = not hands and (body is None or not body.seen)
        return ("spin" if gone else None), d

    fw = face.w
    near = lambda a, b, k: dist(a, b) < k * fw
    elbows_up = bool(body and body.elbows_up)
    d.update(m, gesture=gesture, elbows_up=elbows_up)
    d["palm"] = [palm_up_value(h, face.nose[0]) for h in hands]
    screaming = over("scream_jaw", m, "z_jaw", "jaw")

    if len(hands) >= 2:
        a, b = hands[0], hands[1]
        for top, under in ((a, b), (b, a)):
            if top.horizontal and under.vertical and top.palm[1] < under.palm[1] \
                    and near(under.middle, top.palm, 0.6):
                return "time_out", d
        if near(a.index, b.index, 0.3) and near(a.thumb, b.thumb, 0.3) \
                and (a.index[1] + b.index[1]) < (a.thumb[1] + b.thumb[1]):
            return "heart", d
        if near(a.palm, face.mouth, 0.6) and near(b.palm, face.mouth, 0.6):
            return "cover_nose", d
        on_head = lambda h: (h.palm[1] < face.eye_y and abs(h.palm[0] - face.nose[0]) < 1.1 * fw
                             and h.palm[1] > face.top[1] - 0.8 * face.h)
        if on_head(a) and on_head(b) and screaming:
            return "crashing_out", d
        one_each_side = (a.palm[0] < face.nose[0]) != (b.palm[0] < face.nose[0])
        if one_each_side and a.open and b.open and palm_up(a, face.nose[0]) and palm_up(b, face.nose[0]):
            return "dont_know", d

    # A named thumbs up is deliberate, so it beats the one-hand geometry and the
    # arm-raise below; the two-hand shapes above have already had their say.
    if any(h.gesture == "Thumb_Up" and h.gesture_score >= T["gesture_score"] for h in hands):
        return "thumbs_up", d

    near_head = lambda h: abs(h.palm[0] - face.nose[0]) < 1.3 * fw and h.palm[1] < face.eye_y + 0.3 * face.h
    if elbows_up and all(near_head(h) for h in hands):
        return ("crashing_out" if screaming else "dance"), d

    for h in hands:
        if near(h.thumb, face.nose, 0.35) and near(h.index, face.nose, 0.35) and near(h.thumb, h.index, 0.3):
            return "nose_closed", d
        if near(h.index, face.mouth, 0.22) and not near(h.palm, face.mouth, 0.3):
            return "flirty", d

    if over("jaw_open", m, "z_jaw", "jaw"):
        return "open_mouth", d
    if len(hands) >= 2 and gesture > T["gesture"]:
        return "talking_to_wall", d
    return None, d


def draw_hud(img, shown, raw, d, face, hands, body, base):
    if face:
        x0, y0, x1, y1 = face.box
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 1)
    for h in hands:
        cv2.circle(img, (int(h.palm[0]), int(h.palm[1])), 6, (0, 200, 255), -1)
    if body and body.seen:
        for pt in np.vstack([body.shoulders, body.elbows]):
            cv2.circle(img, (int(pt[0]), int(pt[1])), 6, (255, 120, 0), -1)
    g = d.get
    palms = " ".join("--" if v is None else f"{v:+.2f}" for v in (g("palm") or []))
    speeds = " ".join("--" if v is None else f"{v:.2f}" for v in (g("speeds") or []))
    named = "  ".join(f"{name} {score:.2f}" for name, score in (g("gestures") or []))
    lines = [
        (f"showing: {shown or '-'}   raw: {raw or '-'}   hands: {g('hands', 0)}"
         f"   elbows up: {'Y' if g('elbows_up') else 'n'}", (0, 255, 0)),
        (f"palm {palms or '--'}  up below {T['palm_up']:+.2f}", (0, 255, 0)),
        (f"jaw {g('jaw', 0):.2f} = {g('z_jaw', 0):+.1f}s/{Z['jaw_open']:.0f}   "
         f"gesture {g('gesture', 0):.3f} ({speeds or '--'})", (0, 255, 0)),
        (f"recognised: {named or '--'}", (0, 255, 0)),
        (("NOT CALIBRATED - generic baseline, everything is harder to trigger. press 'c'"
          if base.generic else
          f"calibrated {base.made} on {base.samples} frames   (s = sigma above your neutral)"),
         (0, 140, 255) if base.generic else (200, 200, 200)),
        ("keys: q quit  d hud  c recalibrate  1-9 0 - = ] test poses", (0, 255, 0)),
    ]
    for i, (t, colour) in enumerate(lines):
        y = 24 + 22 * i
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1)


def main(argv=None):
    args = parse_args(argv)
    resources = Shutdown()
    try:
        calib_path = os.path.join(HERE, CALIB_FILE)
        base = Baseline() if args.no_calibration else Baseline.load(calib_path)
        if base.generic and not args.calibrate and not args.no_calibration:
            print(f"No usable {CALIB_FILE}. Running on the generic baseline — everything is harder to\n"
                  f"trigger than it should be. Run:  python {os.path.basename(__file__)} --calibrate")

        model_paths = ensure_models()
        if not args.skip_check:
            preflight(model_paths["face_landmarker.task"], model_paths["gesture_recognizer.task"])

        cap = resources.own(open_camera(args.camera, args.size), "release")
        frame = startup_frame(cap)
        if frame is None:
            sys.exit(f"Could not read from camera {args.camera}.\n"
                     "  - try --camera 1\n"
                     "  - System Settings > Privacy & Security > Camera: allow your terminal app, then re-run")
        H, W = frame.shape[:2]
        print(f"Camera {args.camera}: {W}x{H}")

        clock = Clock()
        window = "it's giving v2  (q quit, d HUD, c recalibrate, 1-9 0 - = ] test)"

        if args.calibrate:
            face_det = resources.own(vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=model_paths["face_landmarker.task"]),
                running_mode=vision.RunningMode.VIDEO, num_faces=1, output_face_blendshapes=True)))
            new = run_calibration(cap, face_det, clock, args, W, H, window)
            if new is None:
                sys.exit(1)
            try:
                new.save(calib_path)
            except OSError as error:
                print(f"Could not save {CALIB_FILE} ({error}). The saved file is untouched.", file=sys.stderr)
                sys.exit(1)
            print(f"Saved {CALIB_FILE}. Now run:  python {os.path.basename(__file__)}")
            return

        assets = load_assets(POSES)

        vcam = resources.own(open_virtual_camera(W, H)) if not args.no_vcam else None
        face_det, hand_det, pose_det = build_detectors(model_paths, resources.own)
        motion = Motion()
        shown, hold, show_hud = None, 0, True
        arm = {p: 0 for p in POSES}
        shown_since = 0.0
        forced, forced_until = None, 0.0
        sm_center, sm_h = np.array([W / 2, H / 2], np.float32), H * 0.45
        sm_brow = H * 0.55
        print("Running. Focus the preview window: q quit, d HUD, c recalibrate, 1-9 0 - = ] test a pose")

        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped returning frames.")
                break
            if frame.shape[0] != H or frame.shape[1] != W:
                frame = cv2.resize(frame, (W, H))
            if not args.no_flip:
                frame = cv2.flip(frame, 1)

            ts = clock.next()
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            fr = face_det.detect_for_video(mp_img, ts)
            hr = hand_det.recognize_for_video(mp_img, ts)
            pr = pose_det.detect_for_video(mp_img, ts)
            face = Face(fr.face_landmarks[0], fr.face_blendshapes[0] if fr.face_blendshapes else None, W, H) \
                if fr.face_landmarks else None
            hands = hands_from_result(hr, W, H)
            body = Body(pr.pose_landmarks[0], W, H) if pr.pose_landmarks else None

            m = measure(face, base) if face is not None else {}
            gesture = motion.update(hands, face)
            raw, dbg = decide(face, hands, body, gesture, m)
            dbg["speeds"] = motion.speeds
            dbg["gestures"] = [(h.gesture, h.gesture_score) for h in hands]

            fired = None
            for p in POSES:
                arm[p] = arm[p] + 1 if raw == p else 0
                if raw == p and arm[p] >= ARM.get(p, 3):
                    fired = p
            now = time.monotonic()
            if forced and now < forced_until:
                fired = forced
            elif forced in KEY_ONLY and shown == forced:
                # A key-only clip has played its loop: clear it now, with no
                # hold, unless a gesture took the frame above.
                hold, forced = 0, None
            if fired:
                if fired != shown:
                    shown_since = now
                shown, hold = fired, HOLD_FRAMES
            elif hold > 0:
                hold -= 1
            else:
                shown = None

            if face is not None:
                sm_center = 0.7 * sm_center + 0.3 * np.array(face.center, np.float32)
                sm_brow = 0.7 * sm_brow + 0.3 * face.brow[1]
                sm_h = 0.7 * sm_h + 0.3 * face.h

            if shown:
                asset = assets[shown]
                idx = asset.frame_at(int((now - shown_since) * 1000))
                x, y, h, _ = place_meme(W, H, asset.aspect, float(sm_center[0]), sm_brow, sm_h)
                sprite = asset.scaled(idx, h)
                overlay(frame, sprite, x, y)

            if vcam:
                vcam.send(frame)
                vcam.sleep_until_next_frame()

            preview = frame
            if show_hud:
                preview = frame.copy()
                draw_hud(preview, shown, raw, dbg, face, hands, body, base)
            cv2.imshow(window, preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d"):
                show_hud = not show_hud
            elif key == ord("c"):
                new = run_calibration(cap, face_det, clock, args, W, H, window)
                if new is not None:
                    base = new
                    try:
                        base.save(calib_path)
                        print(f"Saved {CALIB_FILE}.")
                    except OSError as e:
                        print(f"Could not save {CALIB_FILE} ({e}). "
                              "This session uses the new baseline; the saved file is untouched.")
                motion, shown, hold = Motion(), None, 0
                arm = {p: 0 for p in POSES}
            elif 0 < key < 256:
                pose = pose_for_key(chr(key), POSES)
                if pose is not None:
                    forced, forced_until = pose, now + show_seconds(pose, assets[pose].total)
                    shown, shown_since = pose, now
    finally:
        resources.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

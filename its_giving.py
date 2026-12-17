#!/usr/bin/env python3
"""
its_giving.py — meme reactions on top of your face, live in Zoom / Meet.

MediaPipe tracks your face, hands and upper body; when a pose matches, the
matching image or GIF is pasted above your face, so your face stays visible,
and the frame goes out through a virtual camera. See README.md.

  python its_giving.py [--camera 1] [--no-vcam] [--size 640x480] [--no-flip]

Keys:  q quit   d toggle HUD   1-8 0 = ] force-show a pose
"""
import argparse
import os
import platform
import re
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from meme_placement import place_meme
from reaction_assets import load_assets
from reaction_keys import pose_for_key

POSES = ["time_out", "heart", "cover_nose", "crashing_out", "dance", "nose_closed", "flirty", "dont_know",
         "open_mouth", "talking_to_wall", "spin"]

HOLD_FRAMES = 10
PALM_FLAT = 0.8
ARM = {
    "spin": 15, "talking_to_wall": 6, "dance": 6, "crashing_out": 4, "dont_know": 4,
    "open_mouth": 4,
}
T = dict(
    jaw_open=0.5,
    scream_jaw=0.3,
    gesture=0.035,
)

MODELS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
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


def preflight(model_path):
    """Check detector startup in a subprocess so a native abort stays isolated."""
    code = (
        "import sys\n"
        "from mediapipe.tasks import python as t\n"
        "from mediapipe.tasks.python import vision\n"
        "vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(\n"
        "    base_options=t.BaseOptions(model_asset_path=sys.argv[1]),\n"
        "    running_mode=vision.RunningMode.VIDEO, num_faces=1,\n"
        "    output_face_blendshapes=True)).close()\n"
    )
    proc = subprocess.run([sys.executable, "-c", code, model_path], capture_output=True, text=True)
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
    hand = track(vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_paths["hand_landmarker.task"]),
        running_mode=vision.RunningMode.VIDEO, num_hands=2)))
    pose = track(vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_paths["pose_landmarker_lite.task"]),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)))
    return face, hand, pose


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
    def __init__(self, lms, W, H):
        p = np.array([[l.x * W, l.y * H] for l in lms], np.float32)
        self.palm = p[[0, 5, 9, 13, 17]].mean(0)
        self.thumb, self.index, self.middle = p[4], p[8], p[12]
        d = p[9] - p[0]
        self.horizontal = abs(d[0]) > 1.5 * abs(d[1])
        self.vertical = abs(d[1]) > 1.5 * abs(d[0])
        ext = [dist(p[0], p[t]) > 1.2 * dist(p[0], p[t - 2]) for t in (8, 12, 16, 20)]
        self.open = sum(ext) >= 3
        # A hand pointing away from the lens is seen from above, so its palm
        # length is foreshortened; an upright one is about as long as it is wide.
        self.flat = dist(p[0], p[9]) < PALM_FLAT * dist(p[5], p[17])
        # Twice the signed area of the wrist, index knuckle and little knuckle.
        # Its sign, together with which hand this is, says which face of the hand
        # is towards the lens; see palm_up().
        self.winding = float((p[5][0] - p[0][0]) * (p[17][1] - p[0][1])
                             - (p[5][1] - p[0][1]) * (p[17][0] - p[0][0]))


def palm_up(hand, centre_x):
    """True when a flat hand lies palm to the lens, palms up in a shrug.

    The winding says which face of the hand is towards the lens, but its sign
    depends on which hand it is. Hands in a shrug sit on their own side of the
    body, so the centre line of the face names the side: a hand to the right of
    it winds positive when its palm faces up, one to its left winds negative,
    and the back of the hand is the other way round. Those signs were measured
    on real MediaPipe landmarks (see the comment above the return), not derived.

    The frame is mirrored before detection, which reverses both the winding and
    the side, so --no-flip needs no separate case. MediaPipe's handedness label
    is not used for the same reason: mirroring inverts that label as well, and
    the direction of the inversion cannot be checked without a live camera.
    """
    if not hand.flat or hand.winding == 0:
        return False
    right_of_centre = hand.palm[0] >= centre_x
    # Measured on a real photo of a raised palm through the bundled hand and face models:
    # the raised right palm, right of the face once the frame is flipped as the
    # app feeds it, gives a positive winding (and a negative one on the
    # unflipped frame, where the same hand sits left of the face).
    return (hand.winding > 0) == right_of_centre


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
    """Smoothed hand speed across frames, in face-widths per frame."""

    def __init__(self):
        self.prev, self.energy, self.fw = [], 0.0, 200.0

    def update(self, hands, face):
        if face is not None:
            self.fw = max(face.w, 1.0)
        cur = [h.palm for h in hands]
        speed = 0.0
        if cur and self.prev:
            moved = [min(dist(c, p) for p in self.prev) for c in cur]
            moved = [m for m in moved if m < self.fw]
            if moved:
                speed = max(moved) / self.fw
        self.energy = 0.8 * self.energy + 0.2 * speed
        self.prev = cur
        return self.energy


def decide(face, hands, body, gesture):
    """Return (pose or None, debug dict)."""
    d = {"hands": len(hands)}
    if face is None:
        gone = not hands and (body is None or not body.seen)
        return ("spin" if gone else None), d

    fw = face.w
    near = lambda a, b, k: dist(a, b) < k * fw
    jaw = face.b("jawOpen")
    elbows_up = bool(body and body.elbows_up)
    d.update(jaw=jaw, gesture=gesture, elbows_up=elbows_up)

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
        if on_head(a) and on_head(b) and jaw > T["scream_jaw"]:
            return "crashing_out", d
        if all(h.open and palm_up(h, face.nose[0]) for h in hands):
            return "dont_know", d

    near_head = lambda h: abs(h.palm[0] - face.nose[0]) < 1.3 * fw and h.palm[1] < face.eye_y + 0.3 * face.h
    if elbows_up and all(near_head(h) for h in hands):
        return ("crashing_out" if jaw > T["scream_jaw"] else "dance"), d

    for h in hands:
        if near(h.thumb, face.nose, 0.35) and near(h.index, face.nose, 0.35) and near(h.thumb, h.index, 0.3):
            return "nose_closed", d
        if near(h.index, face.mouth, 0.22) and not near(h.palm, face.mouth, 0.3):
            return "flirty", d

    if jaw > T["jaw_open"]:
        return "open_mouth", d
    if hands and gesture > T["gesture"]:
        return "talking_to_wall", d
    return None, d


def draw_hud(img, shown, raw, d, face, hands, body):
    if face:
        x0, y0, x1, y1 = face.box
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 1)
    for h in hands:
        cv2.circle(img, (int(h.palm[0]), int(h.palm[1])), 6, (0, 200, 255), -1)
    if body and body.seen:
        for pt in np.vstack([body.shoulders, body.elbows]):
            cv2.circle(img, (int(pt[0]), int(pt[1])), 6, (255, 120, 0), -1)
    lines = [
        f"showing: {shown or '-'}   raw: {raw or '-'}   hands: {d.get('hands', 0)}   elbows up: {'Y' if d.get('elbows_up') else 'n'}",
        f"jaw {d.get('jaw', 0):.2f}  gesture {d.get('gesture', 0):.3f}",
        "keys: q quit  d hud  1-8 0 = ] test poses",
    ]
    for i, t in enumerate(lines):
        y = 24 + 22 * i
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)


def main(argv=None):
    args = parse_args(argv)
    resources = Shutdown()
    try:
        model_paths = ensure_models()
        if not args.skip_check:
            preflight(model_paths["face_landmarker.task"])
        assets = load_assets(POSES)

        cap = resources.own(open_camera(args.camera, args.size), "release")
        frame = startup_frame(cap)
        if frame is None:
            sys.exit(f"Could not read from camera {args.camera}.\n"
                     "  - try --camera 1\n"
                     "  - System Settings > Privacy & Security > Camera: allow your terminal app, then re-run")
        H, W = frame.shape[:2]
        print(f"Camera {args.camera}: {W}x{H}")

        vcam = resources.own(open_virtual_camera(W, H)) if not args.no_vcam else None
        face_det, hand_det, pose_det = build_detectors(model_paths, resources.own)
        motion = Motion()
        shown, hold, show_hud = None, 0, True
        arm = {p: 0 for p in POSES}
        shown_since = 0.0
        forced, forced_until = None, 0.0
        sm_center, sm_h = np.array([W / 2, H / 2], np.float32), H * 0.45
        sm_brow = H * 0.55
        t_start, last_ts = time.monotonic(), -1
        print("Running. Focus the preview window: q quit, d HUD, 1-8 0 = ] test a pose")

        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped returning frames.")
                break
            if frame.shape[0] != H or frame.shape[1] != W:
                frame = cv2.resize(frame, (W, H))
            if not args.no_flip:
                frame = cv2.flip(frame, 1)

            ts = int((time.monotonic() - t_start) * 1000)
            ts = last_ts = max(ts, last_ts + 1)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            fr = face_det.detect_for_video(mp_img, ts)
            hr = hand_det.detect_for_video(mp_img, ts)
            pr = pose_det.detect_for_video(mp_img, ts)
            face = Face(fr.face_landmarks[0], fr.face_blendshapes[0] if fr.face_blendshapes else None, W, H) \
                if fr.face_landmarks else None
            hands = [Hand(h, W, H) for h in hr.hand_landmarks]
            body = Body(pr.pose_landmarks[0], W, H) if pr.pose_landmarks else None

            gesture = motion.update(hands, face)
            raw, dbg = decide(face, hands, body, gesture)

            fired = None
            for p in POSES:
                arm[p] = arm[p] + 1 if raw == p else 0
                if raw == p and arm[p] >= ARM.get(p, 3):
                    fired = p
            now = time.monotonic()
            if forced and now < forced_until:
                fired = forced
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
                draw_hud(preview, shown, raw, dbg, face, hands, body)
            cv2.imshow("Reaction Cam  (q quit, d HUD, 1-8 0 = ] test)", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d"):
                show_hud = not show_hud
            elif 0 < key < 256:
                pose = pose_for_key(chr(key), POSES)
                if pose is not None:
                    forced, forced_until = pose, now + 2.0
    finally:
        resources.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

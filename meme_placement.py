"""Where the meme sits on the frame, shared by both entry points.

The meme goes above the face, not over it. Its bottom edge rests just above
the eyebrows, so the eyes, nose and mouth stay visible while the forehead and
hair are free to be covered. It is centred on the face from side to side and
follows the face as it moves.

Sizing
------
The meme is one face height tall to begin with. When there is less room
between the eyebrow line and the top of the frame, it shrinks to fit, but
never below ``MIN_MEME_FACE_HEIGHTS`` of a face height. Below that floor it
stops shrinking: the bottom stays just above the eyebrows and the top of the
meme runs past the top of the frame, where the overlay clips it. That keeps
the eyes clear even when the face is right at the top of the frame.

A meme wider than the frame is narrowed by reducing its height, so a very wide
meme can end up shorter than the floor to stay inside the frame. Left and
right, the meme is clamped inside the frame whatever the face position.

The function is pure: no camera, no detector, no OpenCV. The entry points
smooth the face centre, eyebrow line and height, then pass them in.
"""
import math

# Meme height as a multiple of the face height, and the smallest it may shrink to.
MEME_FACE_HEIGHTS = 1.0
MIN_MEME_FACE_HEIGHTS = 0.35

# Clear space between the meme's bottom edge and the eyebrow line, in face heights.
BROW_CLEARANCE = 0.03

# Sprite heights are rounded down to a multiple of this, which keeps the resize
# cache in reaction_assets from growing a new entry for every frame.
HEIGHT_STEP = 8


def place_meme(frame_w, frame_h, aspect, center_x, brow_y, face_h):
    """Return ``(x, y, height, width)`` for a meme that sits above the face.

    ``aspect`` is the sprite's width divided by its height. ``center_x`` is the
    face centre and ``brow_y`` the eyebrow line, both in pixels; ``face_h`` is
    the face height in pixels. ``(x, y)`` is the sprite's top-left corner and
    may be negative only at the top, where the overlay clips it.
    """
    frame_w = max(int(frame_w), 1)
    frame_h = max(int(frame_h), 1)
    aspect = max(float(aspect), 0.01)
    face_h = max(float(face_h), 1.0)
    brow_y = min(max(float(brow_y), 0.0), float(frame_h))

    bottom = brow_y - BROW_CLEARANCE * face_h
    room = max(bottom, 0.0)
    floor = face_h * MIN_MEME_FACE_HEIGHTS

    height = min(face_h * MEME_FACE_HEIGHTS, float(frame_h))
    if height > room:
        height = max(room, floor)

    height = max(HEIGHT_STEP, int(height) // HEIGHT_STEP * HEIGHT_STEP)
    if height < floor:
        # Rounding down crossed the floor, so round up: a floor is a floor.
        height = max(HEIGHT_STEP, int(math.ceil(floor / HEIGHT_STEP)) * HEIGHT_STEP)
    height = min(height, frame_h)

    width = max(1, int(round(height * aspect)))
    while width > frame_w and height > HEIGHT_STEP:
        height = max(HEIGHT_STEP, height - HEIGHT_STEP)
        width = max(1, int(round(height * aspect)))
    width = min(width, frame_w)

    x = int(round(center_x - width / 2.0))
    x = min(max(x, 0), frame_w - width)
    y = int(round(bottom - height))
    return x, y, height, width

"""Preview key bindings and show time, used by both reaction camera entry points."""

PREVIEW_KEYS = {
    "time_out": "1", "heart": "2", "cover_nose": "3", "crashing_out": "4",
    "dance": "5", "nose_closed": "6", "flirty": "7", "dont_know": "8",
    "subway_surfers": "9", "open_mouth": "0", "thumbs_up": "-",
    "talking_to_wall": "=", "spin": "]",
}

# Reactions no gesture shows. They stay in POSES so the image loads and the key
# works, and they have no branch in decide() and no ARM entry, so a key press is
# the only way to see them. Adding another is one name in this set.
KEY_ONLY = {"subway_surfers"}

SHOW_SECONDS = 2.0


def pose_for_key(key, poses):
    """Return the reaction for a key when that reaction is available."""
    for pose, bound_key in PREVIEW_KEYS.items():
        if bound_key == key and pose in poses:
            return pose
    return None


def show_seconds(pose, total_ms):
    """How long a forced reaction stays on screen.

    A key-only reaction plays its image once through, and for at least the usual
    two seconds, so a clip with a five-second loop gets its whole loop. Every
    other reaction gets the two seconds whatever its image does.
    """
    if pose in KEY_ONLY:
        return max(SHOW_SECONDS, total_ms / 1000.0)
    return SHOW_SECONDS

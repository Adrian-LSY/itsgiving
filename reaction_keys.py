"""Preview key bindings used by both reaction camera entry points."""

PREVIEW_KEYS = {
    "time_out": "1", "heart": "2", "cover_nose": "3", "crashing_out": "4",
    "dance": "5", "nose_closed": "6", "flirty": "7", "dont_know": "8",
    "open_mouth": "0", "talking_to_wall": "=", "spin": "]",
}


def pose_for_key(key, poses):
    """Return the reaction for a key when that reaction is available."""
    for pose, bound_key in PREVIEW_KEYS.items():
        if bound_key == key and pose in poses:
            return pose
    return None

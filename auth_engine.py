import re
import os
import pickle
import numpy as np
import face_recognition

DB_PATH       = "database/"
LECTURER_PATH = "database/lecturers/"
os.makedirs(DB_PATH, exist_ok=True)
os.makedirs(LECTURER_PATH, exist_ok=True)

_SAFE_NAME = re.compile(r'^[a-z0-9_]{1,64}$')


def _safe_path(base: str, username: str) -> str:
    """Return an absolute path only if username is safe; raises ValueError otherwise."""
    if not _SAFE_NAME.match(username):
        raise ValueError(f"Unsafe username: {username!r}")
    base_abs = os.path.realpath(base)
    target   = os.path.realpath(os.path.join(base_abs, f"{username}.pkl"))
    if not target.startswith(base_abs + os.sep):
        raise ValueError("Path traversal detected")
    return target


def _load_encodings_from_dir(path):
    names, encodings = [], []
    base_abs = os.path.realpath(path)
    for fname in os.listdir(path):
        if not fname.endswith(".pkl"):
            continue
        full = os.path.realpath(os.path.join(path, fname))
        if not full.startswith(base_abs + os.sep):
            continue
        with open(full, "rb") as fh:
            encodings.append(np.array(pickle.load(fh)))
        names.append(fname[:-4])
    return names, encodings


def get_encoding_from_frame(rgb_frame):
    locations = face_recognition.face_locations(rgb_frame, model="hog")
    if not locations:
        return None, None
    encodings = face_recognition.face_encodings(rgb_frame, locations, num_jitters=1)
    if not encodings:
        return None, None
    return encodings[0], locations[0]


def identify_face(encoding, known_encodings, known_names, tolerance=0.5):
    if not known_encodings:
        return None
    distances = face_recognition.face_distance(known_encodings, encoding)
    best = int(np.argmin(distances))
    return known_names[best] if distances[best] <= tolerance else None


def load_all_encodings(usernames=None):
    names, encodings = [], []
    base_abs = os.path.realpath(DB_PATH)
    for fname in os.listdir(DB_PATH):
        if not fname.endswith(".pkl"):
            continue
        name = fname[:-4]
        if usernames and name not in usernames:
            continue
        full = os.path.realpath(os.path.join(DB_PATH, fname))
        if not full.startswith(base_abs + os.sep):
            continue
        with open(full, "rb") as fh:
            encodings.append(np.array(pickle.load(fh)))
        names.append(name)
    return names, encodings


def load_lecturer_encodings():
    return _load_encodings_from_dir(LECTURER_PATH)


def save_lecturer(username, encoding):
    path = _safe_path(LECTURER_PATH, username)
    with open(path, "wb") as f:
        pickle.dump(encoding, f)


def save_user(username, encoding):
    path = _safe_path(DB_PATH, username)
    with open(path, "wb") as f:
        pickle.dump(encoding, f)


def load_user_encoding(username):
    try:
        path = _safe_path(DB_PATH, username)
    except ValueError:
        return None
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def list_users():
    return [f[:-4] for f in os.listdir(DB_PATH) if f.endswith(".pkl")]


def list_lecturers():
    return [f[:-4] for f in os.listdir(LECTURER_PATH) if f.endswith(".pkl")]

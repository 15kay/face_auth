import re
import os
import io
import csv
import json
import threading
import requests as http_requests
from datetime import datetime
from html import escape

import cv2
import numpy as np
from flask import Flask, Response, request, jsonify, render_template, make_response
import auth_engine

# PHP portal base URL — adjust if Apache runs on a different port
PORTAL_URL = os.environ.get('PORTAL_URL', 'http://localhost/face_auth_project/AttendanceHub-Website/portal')

def _portal_post(path, payload):
    """Fire-and-forget POST to the PHP portal. Never raises."""
    try:
        http_requests.post(PORTAL_URL + path, json=payload, timeout=3)
    except Exception:
        pass

app = Flask(__name__)

# Allow the PHP portal (any localhost origin) to call the Flask API
@app.after_request
def _cors(resp):
    resp.headers["Access-Control-Allow-Origin"]  = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp
_camera = None
cam_lock   = threading.Lock()   # guards camera reads
state_lock = threading.Lock()   # guards state mutations

def get_camera():
    global _camera
    if _camera is None or not _camera.isOpened():
        _camera = cv2.VideoCapture(0)
    return _camera

REQUIRED_FRAMES = 4
COOLDOWN_FRAMES = 10
_SAFE_NAME = re.compile(r'^[a-z0-9_]{1,64}$')

state = {
    "mode":            "idle",
    "action":          None,
    "class_id":        None,
    "class_name":      "",
    "progress":        0,
    "status":          "Ready",
    "result":          None,
    "cooldown":        0,
    "known_names":     [],
    "known_encodings": [],
    "lecturer":        None,
    "lecturer_id":     None,   # MySQL user id of the lecturer
    "class_started":   False,
    "start_time":      None,
    "end_time":        None,
    "actual_start":    None,
    "actual_end":      None,
    "total_students":  0,
    "checkin_count":   0,
    "reg_username":    None,
    "db_session_id":   None,   # MySQL attendance_sessions.id
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_name(name: str) -> str | None:
    """Return sanitised lowercase name or None if invalid."""
    name = name.strip().lower()
    return name if _SAFE_NAME.match(name) else None

def _safe_class_id(class_id: str) -> str | None:
    """Allow only alphanumeric + underscore/hyphen class IDs."""
    class_id = class_id.strip()
    return class_id if re.match(r'^[A-Za-z0-9_\-]{1,32}$', class_id) else None

def attendance_path(class_id):
    today = datetime.now().strftime("%Y-%m-%d")
    os.makedirs("attendance", exist_ok=True)
    return os.path.join("attendance", f"{class_id}_{today}.csv")

def log_attendance(class_id, name, action):
    path = attendance_path(class_id)
    now  = datetime.now().strftime("%H:%M:%S")
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["name", "action", "time"])
        w.writerow([name, action, now])
    # Sync to MySQL portal
    snap = _state_snapshot()
    if snap["db_session_id"]:
        _portal_post('/api/sync_attendance.php', {
            'session_id':   snap['db_session_id'],
            'student_name': name,
            'action':       action,
        })

def log_class_event(class_id, event, lecturer):
    path = attendance_path(class_id)
    now  = datetime.now().strftime("%H:%M:%S")
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["name", "action", "time"])
        w.writerow([lecturer, event, now])

def already_checked(class_id, name, action):
    path = attendance_path(class_id)
    if not os.path.exists(path):
        return False
    checkin_actions = {"checkin", "late_checkin"}
    with open(path, newline="") as f:
        records = {row["action"] for row in csv.DictReader(f) if row["name"] == name}
    if action in checkin_actions:
        return bool(records & checkin_actions)
    if action == "checkout":
        return "checkout" in records
    return False

def checkin_count_for(class_id):
    path = attendance_path(class_id)
    if not os.path.exists(path):
        return 0
    checkin_actions = {"checkin", "late_checkin"}
    seen = set()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["action"] in checkin_actions:
                seen.add(row["name"])
    return len(seen)

def _state_snapshot():
    with state_lock:
        return dict(state)

def _state_update(updates: dict):
    with state_lock:
        state.update(updates)


# ── Video stream ──────────────────────────────────────────────────────────────

def gen_frames():
    while True:
        with cam_lock:
            ok, frame = get_camera().read()
        if not ok:
            break

        snap = _state_snapshot()

        if snap["cooldown"] > 0:
            _state_update({"cooldown": snap["cooldown"] - 1})
            _, buf = cv2.imencode(".jpg", frame)
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            continue

        mode = snap["mode"]

        if mode in ("lecturer_login", "reg_lecturer", "registering"):
            rgb = np.ascontiguousarray(frame[:, :, ::-1])
            enc, _ = auth_engine.get_encoding_from_frame(rgb)
            if enc is not None:
                if mode == "lecturer_login":
                    name = auth_engine.identify_face(enc, snap["known_encodings"], snap["known_names"])
                    if name:
                        prog = snap["progress"] + 1
                        if prog >= REQUIRED_FRAMES:
                            _state_update({"mode": "idle", "lecturer": name, "progress": 0,
                                           "result": {"lecturer": name}, "status": f"Welcome, {name}"})
                        else:
                            _state_update({"progress": prog, "status": "Hold still…"})
                    else:
                        _state_update({"status": "Face not recognised", "progress": 0})

                elif mode == "reg_lecturer":
                    prog = snap["progress"] + 1
                    if prog >= REQUIRED_FRAMES:
                        auth_engine.save_lecturer(snap["reg_username"], enc.tolist())
                        _state_update({"mode": "idle", "progress": 0,
                                       "result": {"registered": snap["reg_username"]},
                                       "status": f"{snap['reg_username']} registered"})
                    else:
                        _state_update({"progress": prog, "status": "Hold still…"})

                else:  # registering student
                    prog = snap["progress"] + 1
                    if prog >= REQUIRED_FRAMES:
                        auth_engine.save_user(snap["reg_username"], enc.tolist())
                        _state_update({"mode": "idle", "progress": 0,
                                       "result": {"registered": snap["reg_username"]},
                                       "status": f"{snap['reg_username']} registered"})
                    else:
                        _state_update({"progress": prog, "status": "Hold still…"})
            else:
                _state_update({"status": "No face detected", "progress": 0})

        elif mode == "scanning":
            h, w   = frame.shape[:2]
            cx, cy = w // 2, h // 2
            rgb    = np.ascontiguousarray(frame[:, :, ::-1])
            enc, loc = auth_engine.get_encoding_from_frame(rgb)

            if enc is not None and loc is not None:
                top, right, bottom, left = loc
                face_cx = (left + right) // 2
                face_cy = (top + bottom) // 2
                if abs(face_cx - cx) < 100 and abs(face_cy - cy) < 100:
                    name = auth_engine.identify_face(enc, snap["known_encodings"], snap["known_names"])
                    if name:
                        action = snap["action"]
                        if already_checked(snap["class_id"], name, action):
                            _state_update({"status": f"{name} already recorded", "progress": 0,
                                           "result": {"name": name, "action": action, "already": True},
                                           "mode": "idle", "cooldown": COOLDOWN_FRAMES})
                        else:
                            prog = snap["progress"] + 1
                            if prog >= REQUIRED_FRAMES:
                                log_attendance(snap["class_id"], name, action)
                                new_count = checkin_count_for(snap["class_id"])
                                _state_update({"result": {"name": name, "action": action, "already": False},
                                               "status": f"{name} recorded",
                                               "progress": 0, "mode": "idle",
                                               "cooldown": COOLDOWN_FRAMES,
                                               "checkin_count": new_count})
                            else:
                                _state_update({"progress": prog, "status": "Hold still…"})
                    else:
                        _state_update({"status": "Face not recognised", "progress": 0})
                else:
                    _state_update({"status": "Centre your face", "progress": 0})
            else:
                _state_update({"status": "No face detected", "progress": 0})

        _, buf = cv2.imencode(".jpg", frame)
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/student")
def student():
    return render_template("student.html")

@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/classes")
def get_classes():
    with open("classes.json") as f:
        return jsonify(json.load(f)["classes"])

@app.route("/status")
def status():
    snap = _state_snapshot()
    return jsonify({
        "status":              snap["status"],
        "progress":            snap["progress"],
        "result":              snap["result"],
        "mode":                snap["mode"],
        "lecturer":            snap["lecturer"],
        "class_started":       snap["class_started"],
        "start_time":          snap["start_time"],
        "end_time":            snap["end_time"],
        "actual_start":        snap["actual_start"],
        "actual_end":          snap["actual_end"],
        "total_students":      snap["total_students"],
        "checkin_count":       snap["checkin_count"],
        "registered_students": len(auth_engine.list_users()),
    })

@app.route("/cancel", methods=["POST"])
def cancel():
    _state_update({"mode": "idle", "progress": 0, "result": None,
                   "status": "Ready", "cooldown": 0})
    return jsonify({"ok": True})

@app.route("/active_session")
def active_session():
    snap = _state_snapshot()
    if not snap["class_id"] or not snap["class_started"]:
        return jsonify({"active": False})
    return jsonify({
        "active":     True,
        "class_id":   snap["class_id"],
        "class_name": snap["class_name"],
        "end_time":   snap["end_time"],
    })

@app.route("/attendance/<class_id>")
def get_attendance(class_id):
    safe_id = _safe_class_id(class_id)
    if not safe_id:
        return jsonify({"error": "invalid class_id"}), 400
    path = attendance_path(safe_id)
    if not os.path.exists(path):
        return jsonify([])
    with open(path) as f:
        return jsonify(list(csv.DictReader(f)))

@app.route("/download_attendance/<class_id>")
def download_attendance(class_id):
    safe_id = _safe_class_id(class_id)
    if not safe_id:
        return jsonify({"error": "invalid class_id"}), 400
    path = attendance_path(safe_id)
    if not os.path.exists(path):
        return jsonify({"error": "no attendance file"}), 404
    today = datetime.now().strftime("%Y-%m-%d")
    with open(path) as f:
        content = f.read()
    resp = make_response(content)
    resp.headers["Content-Type"] = "text/csv"
    resp.headers["Content-Disposition"] = f'attachment; filename="{safe_id}_{today}.csv"'
    return resp

@app.route("/attendance_summary")
def attendance_summary():
    snap = _state_snapshot()
    if not snap["class_id"]:
        return jsonify([])
    path = attendance_path(snap["class_id"])
    if not os.path.exists(path):
        return jsonify([])
    skip = {"class_start", "class_end"}
    with open(path, newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["action"] not in skip]
    return jsonify(list(reversed(rows)))

@app.route("/students")
def list_students():
    return jsonify(auth_engine.list_users())


# ── Session ───────────────────────────────────────────────────────────────────

@app.route("/start_session", methods=["POST"])
def start_session():
    data        = request.json or {}
    class_id    = _safe_class_id(data.get("class_id", ""))
    if not class_id:
        return jsonify({"error": "invalid class_id"}), 400
    class_name  = escape(data.get("class_name", "").strip())[:120]
    lecturer_id = int(data.get("lecturer_id", 0) or 0)
    names, encodings = auth_engine.load_all_encodings()
    with open("classes.json") as f:
        classes = json.load(f)["classes"]
    total = next((c["total_students"] for c in classes if c["id"].strip() == class_id), 0)

    # Open a session row in MySQL
    db_session_id = None
    if lecturer_id:
        try:
            r = http_requests.post(PORTAL_URL + '/api/session_control.php', json={
                'action':      'open',
                'course_code': class_id,
                'lecturer_id': lecturer_id,
            }, timeout=3)
            resp = r.json()
            db_session_id = resp.get('session_id')
        except Exception:
            pass

    _state_update({"mode": "idle", "action": None, "class_id": class_id,
                   "class_name": class_name, "progress": 0, "status": "Ready",
                   "result": None, "cooldown": 0, "class_started": False,
                   "start_time": None, "end_time": None,
                   "actual_start": None, "actual_end": None,
                   "total_students": total, "checkin_count": 0,
                   "known_names": names, "known_encodings": encodings,
                   "lecturer_id": lecturer_id, "db_session_id": db_session_id})
    return jsonify({"ok": True, "student_count": len(names), "total_students": total,
                    "db_session_id": db_session_id})

@app.route("/start_class", methods=["POST"])
def start_class():
    snap = _state_snapshot()
    if not snap["class_id"]:
        return jsonify({"error": "no active session"}), 400
    data = request.json or {}
    now  = datetime.now().strftime("%H:%M:%S")
    _state_update({"class_started": True,
                   "start_time":    data.get("start_time"),
                   "end_time":      data.get("end_time"),
                   "actual_start":  now,
                   "actual_end":    None})
    log_class_event(snap["class_id"], "class_start", snap["lecturer"] or "lecturer")
    return jsonify({"ok": True})

@app.route("/end_class", methods=["POST"])
def end_class():
    snap = _state_snapshot()
    if not snap["class_id"]:
        return jsonify({"error": "no active session"}), 400
    now = datetime.now().strftime("%H:%M:%S")
    _state_update({"class_started": False, "actual_end": now, "mode": "idle", "result": None})
    log_class_event(snap["class_id"], "class_end", snap["lecturer"] or "lecturer")
    # Close the MySQL session
    if snap["db_session_id"]:
        _portal_post('/api/session_control.php', {
            'action':     'close',
            'session_id': snap['db_session_id'],
        })
    return jsonify({"ok": True, "actual_end": now})

@app.route("/scan", methods=["POST"])
def scan():
    data   = request.json or {}
    action = data.get("action")
    if action not in ("checkin", "checkout", "late_checkin"):
        return jsonify({"error": "invalid action"}), 400
    snap = _state_snapshot()
    if not snap["class_id"]:
        return jsonify({"error": "no active session"}), 400
    _state_update({"mode": "scanning", "action": action,
                   "progress": 0, "result": None, "status": "Align your face"})
    return jsonify({"ok": True})


# ── Lecturer ──────────────────────────────────────────────────────────────────

@app.route("/lecturer_login", methods=["POST"])
def lecturer_login():
    names, encodings = auth_engine.load_lecturer_encodings()
    if not names:
        return jsonify({"error": "No lecturers registered"}), 400
    _state_update({"mode": "lecturer_login", "progress": 0, "result": None,
                   "status": "Align your face",
                   "known_names": names, "known_encodings": encodings})
    return jsonify({"ok": True})

@app.route("/register_lecturer", methods=["POST"])
def register_lecturer():
    data     = request.json or {}
    username = _safe_name(data.get("username", ""))
    if not username:
        return jsonify({"error": "Invalid username — use letters, numbers and underscores only"}), 400
    _state_update({"mode": "reg_lecturer", "reg_username": username,
                   "progress": 0, "result": None, "status": "Scanning face…"})
    return jsonify({"ok": True})

@app.route("/lecturer_logout", methods=["POST"])
def lecturer_logout():
    _state_update({"lecturer": None, "mode": "idle", "class_id": None, "result": None})
    return jsonify({"ok": True})


# ── Students ──────────────────────────────────────────────────────────────────

@app.route("/register_student", methods=["POST"])
def register_student():
    data     = request.json or {}
    username = _safe_name(data.get("username", ""))
    if not username:
        return jsonify({"error": "Invalid username — use letters, numbers and underscores only"}), 400
    _state_update({"mode": "registering", "reg_username": username,
                   "progress": 0, "result": None, "status": "Scanning face…"})
    return jsonify({"ok": True})

def _encoding_from_upload(file_storage):
    img = Image.open(io.BytesIO(file_storage.read())).convert("RGB")
    rgb = np.array(img)
    enc, _ = auth_engine.get_encoding_from_frame(rgb)
    if enc is None:
        return None, "No face detected in image"
    return enc, None

@app.route("/register_from_image", methods=["POST"])
def register_from_image():
    username = _safe_name(request.form.get("username", ""))
    role     = request.form.get("role", "student")
    if not username:
        return jsonify({"error": "Invalid username — use letters, numbers and underscores only"}), 400
    if role not in ("student", "lecturer"):
        return jsonify({"error": "invalid role"}), 400
    if "image" not in request.files:
        return jsonify({"error": "image required"}), 400
    enc, err = _encoding_from_upload(request.files["image"])
    if err:
        return jsonify({"error": err}), 400
    if role == "lecturer":
        auth_engine.save_lecturer(username, enc.tolist())
    else:
        auth_engine.save_user(username, enc.tolist())
    return jsonify({"ok": True, "registered": username})

@app.route("/checkin_from_image", methods=["POST"])
def checkin_from_image():
    action = request.form.get("action", "checkin")
    if action not in ("checkin", "checkout", "late_checkin"):
        return jsonify({"error": "invalid action"}), 400
    snap = _state_snapshot()
    if not snap["class_id"]:
        return jsonify({"error": "no active session"}), 400
    if "image" not in request.files:
        return jsonify({"error": "image required"}), 400
    enc, err = _encoding_from_upload(request.files["image"])
    if err:
        return jsonify({"error": err}), 400
    name = auth_engine.identify_face(enc, snap["known_encodings"], snap["known_names"])
    if not name:
        return jsonify({"error": "Face not recognised"}), 400
    if already_checked(snap["class_id"], name, action):
        return jsonify({"ok": True, "name": name, "action": action, "already": True})
    log_attendance(snap["class_id"], name, action)
    return jsonify({"ok": True, "name": name, "action": action, "already": False})


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug, threaded=True)

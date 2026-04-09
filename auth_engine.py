import face_recognition
import cv2
import pickle
import os
import numpy as np

DB_PATH = "database/"

# Ensure directory exists
if not os.path.exists(DB_PATH):
    os.makedirs(DB_PATH)

def capture_face_ui(mode="Registration", stored_encoding=None):
    video_capture = cv2.VideoCapture(0)
    final_encoding = None
    is_match = False
    
    progress = 0
    REQUIRED_PROGRESS = 25 

    while True:
        ret, frame = video_capture.read()
        if not ret: break
        
        height, width, _ = frame.shape
        center_x, center_y = width // 2, height // 2
        radius_x, radius_y = 120, 160
        
        rgb_frame = np.ascontiguousarray(frame[:, :, ::-1])
        
        # We detect faces first
        face_locations = face_recognition.face_locations(rgb_frame)
        
        face_in_guide = False
        overlay_color = (255, 255, 255)
        status_text = "Align face in the guide"

        if face_locations:
            # Fix for Python 3.14/dlib: call encodings WITHOUT passing locations 
            # if the specific mapping is causing issues, OR ensure types are cast.
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
            
            if face_encodings:
                (top, right, bottom, left) = face_locations[0]
                f_center_x, f_center_y = (left + right) // 2, (top + bottom) // 2
                
                if abs(f_center_x - center_x) < 70 and abs(f_center_y - center_y) < 70:
                    face_in_guide = True
                    
                    if mode == "Login" and stored_encoding is not None:
                        # Convert stored_encoding to numpy array just in case
                        matches = face_recognition.compare_faces([np.array(stored_encoding)], face_encodings[0], tolerance=0.5)
                        if matches[0]:
                            is_match = True
                            overlay_color = (0, 255, 0)
                            status_text = "Verified! Hold still..."
                            progress += 1
                        else:
                            overlay_color = (0, 0, 255)
                            status_text = "User Mismatch"
                            progress = 0
                    else:
                        overlay_color = (0, 255, 255)
                        status_text = "Scanning... Hold still"
                        progress += 1
                else:
                    progress = 0
                    status_text = "Center your face"

        # UI DRAWING
        mask = np.zeros_like(frame)
        cv2.ellipse(mask, (center_x, center_y), (radius_x, radius_y), 0, 0, 360, (255, 255, 255), -1)
        frame = cv2.addWeighted(frame, 0.4, cv2.bitwise_and(frame, mask), 0.6, 0)
        angle = int((progress / REQUIRED_PROGRESS) * 360)
        cv2.ellipse(frame, (center_x, center_y), (radius_x + 10, radius_y + 10), 0, -90, -90 + angle, (255, 100, 0), 10)
        cv2.ellipse(frame, (center_x, center_y), (radius_x, radius_y), 0, 0, 360, overlay_color, 2)
        cv2.putText(frame, status_text, (center_x - 120, center_y + radius_y + 50), 2, 0.7, overlay_color, 2)

        cv2.imshow('Biometric Scanner', frame)

        if progress >= REQUIRED_PROGRESS:
            final_encoding = face_encodings[0]
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video_capture.release()
    cv2.destroyAllWindows()
    return final_encoding, is_match

# MISSING FUNCTIONS ADDED BACK HERE:
def save_user(username, encoding):
    with open(os.path.join(DB_PATH, f"{username}.pkl"), "wb") as f:
        pickle.dump(encoding, f)

def load_user_encoding(username):
    path = os.path.join(DB_PATH, f"{username}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None
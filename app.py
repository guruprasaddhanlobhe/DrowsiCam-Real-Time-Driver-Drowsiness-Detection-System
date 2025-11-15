from flask import Flask, Response, render_template, jsonify
import cv2
import numpy as np
import dlib
from imutils import face_utils
import pygame
import threading

app = Flask(__name__)

# Initialize Pygame mixer for audio alert
pygame.mixer.init()
alert_sound = "audio/music.wav"  # Ensure this file exists in the directory
pygame.mixer.music.load(alert_sound)

# Flags to control detection and threading
detecting = False
detection_thread = None

# Load face detector and landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("model/shape_predictor_68_face_landmarks.dat")

# Initialize camera capture
cap = None

# Detection function to run in a separate thread
def drowsiness_detection():
    global detecting, cap
    sleep, drowsy, active = 0, 0, 0
    status = ""
    color = (0, 0, 0)

    def compute(ptA, ptB):
        return np.linalg.norm(ptA - ptB)

    def blinked(a, b, c, d, e, f):
        up = compute(b, d) + compute(c, e)
        down = compute(a, f)
        ratio = up / (2.0 * down)
        return 2 if ratio > 0.25 else 1 if 0.21 < ratio <= 0.25 else 0

    def play_alert():
        if not pygame.mixer.music.get_busy():
            pygame.mixer.music.play()

    while detecting:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        for face in faces:
            x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            landmarks = predictor(gray, face)
            landmarks = face_utils.shape_to_np(landmarks)

            left_blink = blinked(landmarks[36], landmarks[37], landmarks[38], landmarks[41], landmarks[40], landmarks[39])
            right_blink = blinked(landmarks[42], landmarks[43], landmarks[44], landmarks[47], landmarks[46], landmarks[45])

            if left_blink == 0 or right_blink == 0:
                sleep += 1
                drowsy, active = 0, 0
                if sleep > 6:
                    status = "SLEEPING !!!"
                    color = (0, 0, 255)  # Red color for Sleeping state
                    play_alert()
            elif left_blink == 1 or right_blink == 1:
                sleep, active = 0, 0
                drowsy += 1
                if drowsy > 6:
                    status = "Drowsy !"
                    color = (0, 0, 255)  # Red color for Drowsy state
                    play_alert()
            else:
                sleep, drowsy = 0, 0
                active += 1
                if active > 6:
                    status = "Active :)"
                    color = (0, 255, 0)  # Green color for Active state

            # Get text size to position it at the top middle
            (text_width, text_height), baseline = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
            text_x = (frame.shape[1] - text_width) // 2  # Horizontal center
            text_y = text_height + 20  # Top middle with some margin

            # Put status text at the top middle of the frame
            cv2.putText(frame, status, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

            # Draw facial landmarks directly on the frame
            for (x, y) in landmarks:
                cv2.circle(frame, (x, y), 1, (255, 255, 255), -1)

        # Display the frame with updated status text
        cv2.imshow("Drowsiness Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # Escape key to exit
            break

    cap.release()
    cv2.destroyAllWindows()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/start", methods=["POST"])
def start_detection():
    global detecting, detection_thread, cap
    if not detecting:
        detecting = True
        # Reinitialize the camera when starting
        cap = cv2.VideoCapture(0)
        detection_thread = threading.Thread(target=drowsiness_detection)
        detection_thread.start()
    return jsonify({"status": "Detection started"})

@app.route("/stop", methods=["POST"])
def stop_detection():
    global detecting, cap
    detecting = False
    # Release the camera when stopping
    if cap and cap.isOpened():
        cap.release()
    return jsonify({"status": "Detection stopped"})

if __name__ == "__main__":
    app.run(debug=True)

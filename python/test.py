# Importing necessary libraries
import cv2
import numpy as np
import dlib
from imutils import face_utils
import pygame  # For playing audio alert

# Initialize pygame mixer
pygame.mixer.init()
alert_sound = "music.wav"  # Replace with the path to your .wav file
pygame.mixer.music.load(alert_sound)

# Initializing the camera and taking the instance
cap = cv2.VideoCapture(0)

# Read an initial frame and set up the global face_frame variable
ret, f = cap.read()
if not ret or f is None:
    print("Error: Could not read from the webcam. Please check the connection.")
    exit()

face_frame = f.copy()

# Initializing the face detector and landmark detector
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")  # Ensure correct path

# Status marking for the current state
sleep = 0
drowsy = 0
active = 0
status = ""
color = (0, 0, 0)

def compute(ptA, ptB):
    """Compute the Euclidean distance between two points."""
    dist = np.linalg.norm(ptA - ptB)
    return dist

def blinked(a, b, c, d, e, f):
    """Check if an eye is blinked based on landmarks."""
    up = compute(b, d) + compute(c, e)
    down = compute(a, f)
    ratio = up / (2.0 * down)

    # Checking if it is blinked
    if ratio > 0.25:
        return 2
    elif 0.21 < ratio <= 0.25:
        return 1
    else:
        return 0

def play_alert():
    """Play alert sound if it's not already playing."""
    if not pygame.mixer.music.get_busy():  # Check if sound is already playing
        pygame.mixer.music.play()

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Error: Could not read frame. Exiting.")
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    try:
        # Detect faces in the grayscale image
        faces = detector(gray)
    except RuntimeError as e:
        print(f"Error in face detection: {e}")
        continue  # Skip this frame but keep the loop running

    # Detected face in faces array
    for face in faces:
        x1 = face.left()
        y1 = face.top()
        x2 = face.right()
        y2 = face.bottom()

        # Make a copy of the current frame for drawing
        face_frame = frame.copy()
        cv2.rectangle(face_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        landmarks = predictor(gray, face)
        landmarks = face_utils.shape_to_np(landmarks)

        # The numbers are the landmarks which will show the eyes
        left_blink = blinked(landmarks[36], landmarks[37],
                             landmarks[38], landmarks[41], landmarks[40], landmarks[39])
        right_blink = blinked(landmarks[42], landmarks[43],
                              landmarks[44], landmarks[47], landmarks[46], landmarks[45])

        # Now judge what to do for the eye blinks
        if left_blink == 0 or right_blink == 0:
            sleep += 1
            drowsy = 0
            active = 0
            if sleep > 6:
                status = "SLEEPING !!!"
                color = (255, 0, 0)
                play_alert()

        elif left_blink == 1 or right_blink == 1:
            sleep = 0
            active = 0
            drowsy += 1
            if drowsy > 6:
                status = "Drowsy !"
                color = (0, 0, 255)
                play_alert()

        else:
            drowsy = 0
            sleep = 0
            active += 1
            if active > 6:
                status = "Active :)"
                color = (0, 255, 0)

        cv2.putText(frame, status, (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

        # Draw facial landmarks on the face frame
        for n in range(0, 68):
            (x, y) = landmarks[n]
            cv2.circle(face_frame, (x, y), 1, (255, 255, 255), -1)

    cv2.imshow("Frame", frame)
    cv2.imshow("Result of detector", face_frame)

    key = cv2.waitKey(1)
    if key == 27:  # Press 'ESC' to exit the loop
        break

# Release the camera and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()  # Quit the mixer when done

import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import time
import json
import random
from datetime import datetime
import matplotlib.pyplot as plt

# ================== CONFIG ==================
DATA_FILE = "hydration_data.json"
VOICE_ENABLED = True
REMINDER_INTERVAL = 120  # seconds

# Function to create/reinit voice engine
def init_voice_engine():
    engine = pyttsx3.init()
    engine.setProperty("rate", 175)  # speed
    engine.setProperty("volume", 1.0)
    return engine

VOICE_ENGINE = init_voice_engine()

# Motivational quotes
MOTIVATION_QUOTES = [
    "Hydration is the first step to energy!",
    "Your body is 70 percent water. Keep it that way!",
    "Water is your skin’s best friend!",
    "Drink water like it’s your job!",
    "Fitness starts with the basics — water is one of them!",
    "A hydrated body is a happy body!",
    "Strong body, clear mind — water fuels both!",
    "Small sips today, big health tomorrow!",
    "Water helps your heart pump better!",
    "Muscles need water to work at their best!"
]

# ================== HELPER FUNCTIONS ==================
def speak(text):
    if VOICE_ENABLED:
        VOICE_ENGINE.say(text)
        VOICE_ENGINE.runAndWait()

def speak_and_print(text):
    print(text)
    speak(text)

def save_data(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f)

def load_data():
    try:
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {"drink_count": 0, "last_drink": "N/A", "history": []}

# ================== RESET COUNT ON START ==================
data = {"drink_count": 0, "last_drink": "N/A", "history": []}
save_data(data)

# ================== MEDIAPIPE SETUP ==================
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh
GREEN_COLOR = (0, 255, 0)
drawing_spec = mp_drawing.DrawingSpec(color=GREEN_COLOR, thickness=1, circle_radius=1)

# ================== MAIN LOOP ==================
cap = cv2.VideoCapture(0)

with mp_face_mesh.FaceMesh(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    max_num_faces=1
) as face_mesh:

    drink_detected = False
    last_action_time = time.time()
    last_drink_timestamp = time.time()
    last_reminder_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = face_mesh.process(image)

        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=drawing_spec,
                    connection_drawing_spec=drawing_spec
                )

                mouth_top = face_landmarks.landmark[13]
                mouth_bottom = face_landmarks.landmark[14]
                mouth_distance = np.linalg.norm(
                    np.array([mouth_top.x, mouth_top.y]) -
                    np.array([mouth_bottom.x, mouth_bottom.y])
                )

                if mouth_distance < 0.02 and not drink_detected:
                    if time.time() - last_action_time > 1:
                        data["drink_count"] += 1
                        last_drink_time = datetime.now().strftime("%H:%M:%S")
                        data["last_drink"] = last_drink_time
                        data["history"].append(last_drink_time)
                        save_data(data)

                        speak_and_print(f"Drink detected! Total {data['drink_count']}. Great job, keep going!")
                        drink_detected = True
                        last_action_time = time.time()
                        last_drink_timestamp = time.time()
                        last_reminder_time = time.time()

                elif mouth_distance >= 0.02:
                    drink_detected = False

        # Reminder system
        elapsed = time.time() - last_drink_timestamp
        if elapsed >= REMINDER_INTERVAL and time.time() - last_reminder_time >= REMINDER_INTERVAL:
            minutes = int(elapsed // 60)
            quote = random.choice(MOTIVATION_QUOTES)
            speak_and_print(f"It has been {minutes} minutes since your last drink. Time to hydrate! {quote}")
            last_reminder_time = time.time()

        # HUD display
        cv2.putText(image, f"Drinks: {data['drink_count']}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(image, f"Last: {data['last_drink']}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("HydraCoach AI - Monitor", image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

# ================== EXIT CLEANUP ==================
cap.release()
cv2.destroyAllWindows()

# Ensure pyttsx3 speaks after OpenCV closes
exit_engine = pyttsx3.init()
exit_engine.setProperty("rate", 170)
exit_engine.setProperty("volume", 1.0)

final_quote = random.choice(MOTIVATION_QUOTES)
print(f"Great job today! Remember: {final_quote}")
exit_engine.say(f"Great job today! Remember: {final_quote}")
exit_engine.runAndWait()

# ================== SHOW GRAPH ==================
history_times = data["history"]
if history_times:
    times_as_minutes = [int(t.split(":")[1]) + int(t.split(":")[0]) * 60 for t in history_times]
    counts = list(range(1, len(history_times) + 1))

    plt.plot(times_as_minutes, counts, marker='o')
    plt.xlabel("Minutes Since Midnight")
    plt.ylabel("Drink Count")
    plt.title("Hydration Pattern")
    plt.grid(True)
    plt.show()
else:
    print("No drinking data to display.")






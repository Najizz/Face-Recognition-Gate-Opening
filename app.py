import cv2
import os
import time
import numpy as np
from datetime import datetime
from deepface import DeepFace

DB_PATH = "faces"
LOG_FILE = "logs.txt"

if not os.path.exists(DB_PATH):
    os.makedirs(DB_PATH)

video = cv2.VideoCapture(0)

print("Press R → Register face")
print("Press Q → Quit")

last_logged_name = None
last_logged_time = 0
LOG_DELAY = 10

current_name = "No Face"
registration_time = "N/A"

freeze_until = 0
frozen_frame = None


def get_registration_time(name):
    file_path = f"{DB_PATH}/{name}.jpg"
    if os.path.exists(file_path):
        return datetime.fromtimestamp(
            os.path.getctime(file_path)
        ).strftime("%Y-%m-%d %H:%M:%S")
    return "N/A"


def write_log(name):
    global last_logged_name, last_logged_time

    now = time.time()

    if name == "No Face":
        return

    if name != last_logged_name or (now - last_logged_time) > LOG_DELAY:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now()} → {name}\n")

        last_logged_name = name
        last_logged_time = now


while True:

    ret, frame = video.read()
    if not ret:
        break

    detected_label = None

    try:
        result = DeepFace.find(
            img_path=frame,
            db_path=DB_PATH,
            enforce_detection=False,
            model_name="Facenet512",
            silent=True
        )

        if len(result[0]) > 0:
            identity = result[0]['identity'][0]
            detected_label = os.path.basename(identity).split(".")[0]

    except:
        pass

    current_time = time.time()

    # Freeze ONLY if known face detected
    if detected_label is not None and current_time > freeze_until:
        frozen_frame = frame.copy()
        freeze_until = current_time + 5

        current_name = detected_label
        registration_time = get_registration_time(current_name)
        write_log(current_name)

    # AFTER freeze ends → reset if face not detected again
    if current_time > freeze_until and detected_label is None:
        current_name = "No Face"
        registration_time = "N/A"

    # ---------------- LIVE CAMERA WINDOW ---------------- #

    cv2.imshow("Live Camera", frame)

    # ---------------- RECOGNITION WINDOW ---------------- #

    if current_time < freeze_until and frozen_frame is not None:
        camera_screen = frozen_frame.copy()
    else:
        camera_screen = frame.copy()

    cv2.rectangle(camera_screen, (150, 80), (500, 400), (0, 255, 0), 2)

    gate_status = "Open" if current_name != "No Face" else "Closed"

    cv2.rectangle(camera_screen, (20, 20), (450, 120), (0, 0, 0), -1)

    cv2.putText(
        camera_screen,
        f"Name: {current_name}",
        (40, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        camera_screen,
        f"Gate: {gate_status}",
        (40, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2
    )

    cv2.imshow("Recognition Window", camera_screen)

    # ---------------- DETAILS WINDOW ---------------- #

    details_screen = 255 * np.ones((300, 500, 3), dtype="uint8")

    detected_status = detected_label is not None

    cv2.putText(
        details_screen,
        "FACE DETAILS PANEL",
        (100, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2
    )

    cv2.putText(
        details_screen,
        f"Detected : {detected_status}",
        (50, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2
    )

    cv2.putText(
        details_screen,
        f"Name : {current_name}",
        (50, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2
    )

    cv2.putText(
        details_screen,
        f"Registered : {registration_time}",
        (50, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        2
    )

    cv2.putText(
        details_screen,
        f"Last Seen : {datetime.now().strftime('%H:%M:%S')}",
        (50, 250),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        2
    )

    cv2.imshow("Details Window", details_screen)

    # ---------------- LOG WINDOW ---------------- #

    log_screen = 255 * np.ones((400, 500, 3), dtype="uint8")

    cv2.putText(
        log_screen,
        "VERIFICATION LOG",
        (120, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2
    )

    y = 70

    if os.path.exists(LOG_FILE):

        with open(LOG_FILE, "r") as f:
            logs = f.readlines()[-10:]

        for line in logs:
            cv2.putText(
                log_screen,
                line.strip(),
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1
            )
            y += 30

    cv2.imshow("Log Window", log_screen)

    # ---------------- KEY EVENTS ---------------- #

    key = cv2.waitKey(1)

    if key == ord("r"):
        name = input("Enter name: ")
        file_path = f"{DB_PATH}/{name}.jpg"
        cv2.imwrite(file_path, frame)
        print(f"{name} registered successfully ✅")

    if key == ord("q"):
        break


video.release()
cv2.destroyAllWindows()
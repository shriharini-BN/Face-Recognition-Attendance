import cv2
import numpy as np
import os
import winsound
from datetime import datetime
import csv

# Paths
dataset_path = "dataset"
trainer_folder = "trainer"
trainer_path = os.path.join(trainer_folder, "trainer.yml")
attendance_file = "attendance.csv"

# Load recognizer and trainer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(trainer_path)

# Load names mapping
names = (lambda x: x.item() if hasattr(x, "item") and x.shape == () else dict(enumerate(x)))(np.load(os.path.join(trainer_folder, "names.npy"), allow_pickle=True))
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cam = cv2.VideoCapture(0)

login_done = set()  # to mark attendance once per session

# Create CSV file if not exist
if not os.path.exists(attendance_file):
    with open(attendance_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Date", "Time"])  # header

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_detected = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces_detected:
        id_, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        if confidence < 60 and id_ in names:
            name = names[id_]
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, name, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

            if name not in login_done:
                login_done.add(name)
                print(f"{name} logged in ✅")

                # Log attendance in CSV
                now = datetime.now()
                date = now.strftime("%Y-%m-%d")
                time = now.strftime("%H:%M:%S")
                with open(attendance_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([name, date, time])

        else:
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,0,255), 2)
            cv2.putText(frame, "Unknown", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
            winsound.Beep(1000, 200)

    cv2.imshow("Face Login", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cam.release()
cv2.destroyAllWindows()

import cv2
import os
import numpy as np

dataset_path = 'dataset'
trainer_path = 'trainer'

# Create trainer folder if not exists
if not os.path.exists(trainer_path):
    os.makedirs(trainer_path)

# Initialize LBPH recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
ids = []
names = []

# Assign IDs to each folder/person
current_id = 0
label_ids = {}

for person_name in os.listdir(dataset_path):
    person_folder = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_folder):
        continue
    label_ids[person_name] = current_id
    names.append(person_name)
    for img_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        faces.append(img)
        ids.append(current_id)
    current_id += 1

if len(faces) == 0:
    print("No faces found! Check your dataset.")
else:
    recognizer.train(faces, np.array(ids))
    recognizer.save(os.path.join(trainer_path, 'trainer.yml'))
    np.save(os.path.join(trainer_path, 'names.npy'), names)
    print("Training complete! Trainer files saved in 'trainer/' folder.")

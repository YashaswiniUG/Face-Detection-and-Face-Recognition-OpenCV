import cv2
import os
import numpy as np

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []

label_dict = {}
current_label = 0

dataset = "dataset"

for person in os.listdir(dataset):

    person_path = os.path.join(dataset, person)

    if os.path.isdir(person_path):

        label_dict[current_label] = person

        for image in os.listdir(person_path):

            image_path = os.path.join(person_path, image)

            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            faces.append(img)

            labels.append(current_label)

        current_label += 1

recognizer.train(faces, np.array(labels))

if not os.path.exists("trainer"):
    os.makedirs("trainer")

recognizer.save("trainer/trainer.yml")

print("Training Complete!")

# Save label mapping
with open("trainer/labels.txt", "w") as f:
    for key, value in label_dict.items():
        f.write(f"{key},{value}\n")
import cv2
import os

# Load Haar Cascade Face Detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Open Webcam
cap = cv2.VideoCapture(0)

# Create dataset folder
dataset_path = "dataset/yashaswini"

if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

count = 0

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Unable to access webcam.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(100, 100)
    )

    for (x, y, w, h) in faces:

        # Draw rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        # Crop face
        face = gray[y:y+h, x:x+w]

        # Resize to fixed size
        face = cv2.resize(face, (200, 200))

        count += 1

        # Save image
        filename = os.path.join(dataset_path, f"face_{count}.jpg")
        cv2.imwrite(filename, face)

        # Display count
        cv2.putText(
            frame,
            f"Images Saved: {count}/100",
            (10,30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,0),
            2
        )

        # Stop after 100 images
        if count >= 5:
            break

    cv2.imshow("Face Dataset Collection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if count >= 100:
        break

cap.release()
cv2.destroyAllWindows()

print(f"\nDataset collection completed!")
print(f"100 images saved in '{dataset_path}' folder.")
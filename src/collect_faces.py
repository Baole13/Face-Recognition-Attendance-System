import cv2
import os
from src.camera import open_camera
from src.face_detector import detect_faces

SAVE_DIR = "data/raw_faces"
PERSON_NAME = "Bao_Le"   
MAX_IMAGES = 30

os.makedirs(os.path.join(SAVE_DIR, PERSON_NAME), exist_ok=True)

cap = open_camera()
count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    faces = detect_faces(frame)

    for face in faces:
        x, y, w, h = face['box']
        face_img = frame[y:y+h, x:x+w]

        cv2.imshow("Face", face_img)
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

    cv2.imshow("Collect Faces", frame)

    key = cv2.waitKey(1)

    if key == ord('s') and len(faces) == 1:
        count += 1
        path = f"{SAVE_DIR}/{PERSON_NAME}/{count:03}.jpg"
        cv2.imwrite(path, face_img)
        print(f"Saved {path}")

    if count >= MAX_IMAGES or key == 27:
        break

cap.release()
cv2.destroyAllWindows()

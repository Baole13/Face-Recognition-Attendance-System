import cv2
import pickle
from src.camera import open_camera
from src.face_detector import detect_faces
from src.face_encoder import get_embedding
from src.recongnizer import recognize

with open("data/embeddings/faces_embeddings.pkl", "rb") as f:
    known_embeddings = pickle.load(f)

cap = open_camera()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    faces = detect_faces(frame)

    for face in faces:
        x, y, w, h = face['box']
        face_img = frame[y:y+h, x:x+w]

        emb = get_embedding(face_img)
        name, score = recognize(emb, known_embeddings)

        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(
            frame,
            f"{name} ({score:.2f})",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,0),
            2
        )

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

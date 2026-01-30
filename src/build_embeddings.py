import os
import pickle
import cv2
from src.face_encoder import get_embedding

DATA_DIR = "data/raw_faces"
OUTPUT = "data/embeddings/faces_embeddings.pkl"

embeddings = []

for person_name in os.listdir(DATA_DIR):
    person_path = os.path.join(DATA_DIR, person_name)

    if not os.path.isdir(person_path):
        continue

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        emb = get_embedding(img)
        embeddings.append({
            "name": person_name,
            "embedding": emb
        })

os.makedirs("data/embeddings", exist_ok=True)

with open(OUTPUT, "wb") as f:
    pickle.dump(embeddings, f)

print(f"Saved {len(embeddings)} embeddings")

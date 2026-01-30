import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

THRESHOLD = 0.6

def recognize(face_embedding, known_embeddings):
    best_match = None
    best_score = -1

    for item in known_embeddings:
        score = cosine_similarity(
            [face_embedding],
            [item["embedding"]]
        )[0][0]

        if score > best_score:
            best_score = score
            best_match = item["name"]

    if best_score > THRESHOLD:
        return best_match, best_score
    return "Unknown", best_score

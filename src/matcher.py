from typing import Dict, Optional, Tuple

import numpy as np


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_norm = _normalize(a.astype(np.float32))
    b_norm = _normalize(b.astype(np.float32))
    return float(np.dot(a_norm, b_norm))


def best_match(
    query_embedding: np.ndarray,
    known_embeddings: Dict[str, np.ndarray],
) -> Tuple[Optional[str], float]:
    best_name: Optional[str] = None
    best_score = -1.0

    for name, known_embedding in known_embeddings.items():
        score = cosine_similarity(query_embedding, known_embedding)
        if score > best_score:
            best_score = score
            best_name = name

    return best_name, best_score


def is_authorized(similarity: float, threshold: float) -> bool:
    return similarity >= threshold

from pathlib import Path

import cv2
import numpy as np

from config import CONFIG, ensure_directories
from src.database import FaceEmbeddingStore
from src.face_recognizer import InsightFaceEmbedder


def compute_person_embedding(person_dir: Path, embedder: InsightFaceEmbedder) -> np.ndarray | None:
    vectors: list[np.ndarray] = []
    for image_path in sorted(person_dir.glob("*.jpg")):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        emb = embedder.extract_embedding(image)
        if emb is not None:
            vectors.append(emb)

    if not vectors:
        return None

    mean_vec = np.mean(np.stack(vectors, axis=0), axis=0)
    norm = float(np.linalg.norm(mean_vec))
    if norm == 0.0:
        return None
    return (mean_vec / norm).astype(np.float32)


def main() -> None:
    ensure_directories(CONFIG)
    captures_root = CONFIG.captures_dir
    store = FaceEmbeddingStore(CONFIG.faces_dir)
    embedder = InsightFaceEmbedder()

    if not captures_root.exists():
        print(f"No capture directory found: {captures_root}")
        return

    person_dirs = [p for p in sorted(captures_root.iterdir()) if p.is_dir()]
    if not person_dirs:
        print(f"No person folders found in {captures_root}")
        return

    created = 0
    for person_dir in person_dirs:
        emb = compute_person_embedding(person_dir, embedder)
        if emb is None:
            print(f"Skipping {person_dir.name}: no valid face embeddings")
            continue

        output = store.save_embedding(person_dir.name, emb)
        created += 1
        print(f"Saved {output.name} from {person_dir.name}")

    print(f"Done. Created {created} embedding file(s).")


if __name__ == "__main__":
    main()

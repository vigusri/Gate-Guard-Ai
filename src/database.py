import re
from pathlib import Path
from typing import Dict

import numpy as np


class FaceEmbeddingStore:
    def __init__(self, faces_dir: Path) -> None:
        self.faces_dir = faces_dir
        self.faces_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _sanitize_name(name: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower())
        return clean.strip("_") or "unknown"

    @staticmethod
    def _normalize(vector: np.ndarray) -> np.ndarray:
        vector = vector.astype(np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm

    def save_embedding(self, name: str, embedding: np.ndarray) -> Path:
        safe_name = self._sanitize_name(name)
        normalized = self._normalize(embedding)
        output_path = self.faces_dir / f"{safe_name}.npy"
        np.save(output_path, normalized)
        return output_path

    def load_embeddings(self) -> Dict[str, np.ndarray]:
        embeddings: Dict[str, np.ndarray] = {}
        for npy_path in sorted(self.faces_dir.glob("*.npy")):
            try:
                embedding = np.load(npy_path)
            except Exception:
                continue
            if embedding.ndim != 1:
                continue
            embeddings[npy_path.stem] = self._normalize(embedding)
        return embeddings

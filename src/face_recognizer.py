from typing import Optional, Tuple

import cv2
import numpy as np
from insightface.app import FaceAnalysis


class InsightFaceEmbedder:
    def __init__(self, det_size: Tuple[int, int] = (320, 320)) -> None:
        # InsightFace API differs by version: older builds do not accept `providers`.
        try:
            self._app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        except TypeError:
            try:
                self._app = FaceAnalysis(name="buffalo_l")
            except Exception as exc:
                raise RuntimeError(
                    "InsightFace models are missing or incompatible. Run scripts/download_models.ps1 once, "
                    "then start the app again."
                ) from exc
        self._app.prepare(ctx_id=-1, det_size=det_size)

    @staticmethod
    def _normalize(embedding: np.ndarray) -> np.ndarray:
        vector = embedding.astype(np.float32)
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm

    def extract_embedding(self, face_bgr: np.ndarray) -> Optional[np.ndarray]:
        if face_bgr.size == 0:
            return None

        # Upscale tiny crops to improve embedding stability.
        h, w = face_bgr.shape[:2]
        if min(h, w) < 80:
            face_bgr = cv2.resize(face_bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR)

        faces = self._app.get(face_bgr)
        if not faces:
            return None

        best_face = max(faces, key=lambda f: float(getattr(f, "det_score", 0.0)))
        embedding = getattr(best_face, "normed_embedding", None)
        if embedding is None:
            embedding = getattr(best_face, "embedding", None)
        if embedding is None:
            return None

        return self._normalize(np.asarray(embedding))

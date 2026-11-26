from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from config import AppConfig
from src.database import FaceEmbeddingStore
from src.face_detector import MediaPipeFaceDetector
from src.face_recognizer import InsightFaceEmbedder


def _person_capture_dir(captures_dir: Path, person_name: str) -> Path:
    clean_name = FaceEmbeddingStore._sanitize_name(person_name)
    person_dir = captures_dir / clean_name
    person_dir.mkdir(parents=True, exist_ok=True)
    return person_dir


def _sample_quality_ok(face_crop: np.ndarray, config: AppConfig) -> tuple[bool, str]:
    h, w = face_crop.shape[:2]
    if min(h, w) < config.min_enroll_face_size:
        return False, "Face too small"

    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_score < config.min_blur_score:
        return False, "Image too blurry"

    brightness = float(np.mean(gray))
    if brightness < config.min_brightness:
        return False, "Too dark"
    if brightness > config.max_brightness:
        return False, "Too bright"

    return True, "OK"


def capture_samples(
    person_name: str,
    config: AppConfig,
    detector: MediaPipeFaceDetector,
    target_count: int,
) -> Path:
    person_dir = _person_capture_dir(config.captures_dir, person_name)

    cap = cv2.VideoCapture(config.camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)

    captured = 0
    index = 0
    last_feedback = "Align face and press C to capture"
    feedback_color = (0, 255, 0)

    while captured < target_count:
        ok, frame = cap.read()
        if not ok:
            continue

        boxes = detector.detect(frame, max_faces=1)
        preview = frame.copy()

        if boxes:
            x1, y1, x2, y2 = boxes[0]
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                preview,
                f"{person_name}: press C to capture ({captured}/{target_count})",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        else:
            cv2.putText(
                preview,
                "No face detected",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )

        cv2.putText(
            preview,
            last_feedback,
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            feedback_color,
            2,
        )

        cv2.imshow("Enrollment Capture", preview)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("c") and boxes:
            x1, y1, x2, y2 = boxes[0]
            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            ok_quality, reason = _sample_quality_ok(face_crop, config)
            if not ok_quality:
                last_feedback = f"Rejected: {reason}"
                feedback_color = (0, 0, 255)
                continue

            file_path = person_dir / f"sample_{index:03d}.jpg"
            cv2.imwrite(str(file_path), face_crop)
            captured += 1
            index += 1
            last_feedback = "Accepted sample"
            feedback_color = (0, 255, 0)

    cap.release()
    cv2.destroyWindow("Enrollment Capture")
    return person_dir


def build_average_embedding(
    person_samples_dir: Path,
    embedder: InsightFaceEmbedder,
) -> Optional[np.ndarray]:
    embeddings: List[np.ndarray] = []

    for img_path in sorted(person_samples_dir.glob("*.jpg")):
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        embedding = embedder.extract_embedding(image)
        if embedding is not None:
            embeddings.append(embedding)

    if not embeddings:
        return None

    mean_embedding = np.mean(np.stack(embeddings, axis=0), axis=0)
    norm = np.linalg.norm(mean_embedding)
    if norm == 0:
        return None
    return (mean_embedding / norm).astype(np.float32)


def enroll_person(person_name: str, config: AppConfig, target_count: int = 20) -> Dict[str, str]:
    detector = MediaPipeFaceDetector(min_detection_confidence=config.detection_confidence)
    embedder = InsightFaceEmbedder()
    store = FaceEmbeddingStore(config.faces_dir)

    try:
        person_dir = capture_samples(person_name, config, detector, target_count)
        embedding = build_average_embedding(person_dir, embedder)
        if embedding is None:
            return {"ok": "false", "message": "No valid embeddings extracted."}

        output_path = store.save_embedding(person_name, embedding)
        return {"ok": "true", "message": f"Saved embedding: {output_path.name}"}
    finally:
        detector.close()

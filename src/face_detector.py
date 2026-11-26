from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np


BBox = Tuple[int, int, int, int]


class MediaPipeFaceDetector:
    def __init__(self, min_detection_confidence: float = 0.5) -> None:
        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=min_detection_confidence,
        )

    def detect(self, frame_bgr: np.ndarray, max_faces: int = 3) -> List[BBox]:
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._detector.process(frame_rgb)

        boxes: List[BBox] = []
        if not result.detections:
            return boxes

        for detection in result.detections[:max_faces]:
            rel = detection.location_data.relative_bounding_box
            x1 = max(0, int(rel.xmin * w))
            y1 = max(0, int(rel.ymin * h))
            bw = int(rel.width * w)
            bh = int(rel.height * h)
            x2 = min(w, x1 + bw)
            y2 = min(h, y1 + bh)
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))

        return boxes

    def close(self) -> None:
        self._detector.close()

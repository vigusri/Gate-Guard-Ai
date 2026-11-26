import time
import tkinter as tk
import webbrowser
from datetime import datetime
from tkinter import messagebox, simpledialog
from typing import Dict, List, Tuple

import json

import cv2
import numpy as np
from PIL import Image, ImageTk

from config import AppConfig
from src.database import FaceEmbeddingStore
from src.enroll import enroll_person
from src.event_logger import CsvEventLogger
from src.face_detector import BBox, MediaPipeFaceDetector
from src.face_recognizer import InsightFaceEmbedder
from src.local_dashboard import LocalDashboardServer
from src.matcher import best_match, is_authorized


DrawResult = Tuple[BBox, str, str, float, Tuple[int, int, int]]


class GateGuardDashboard:
    def __init__(
        self,
        root: tk.Tk,
        config: AppConfig,
        dashboard_server: LocalDashboardServer,
    ) -> None:
        self.root = root
        self.config = config
        self.dashboard_server = dashboard_server

        self.root.title("Gate Guard")
        self.root.geometry("1000x700")

        self.detector = MediaPipeFaceDetector(config.detection_confidence)
        self.embedder = InsightFaceEmbedder()
        self.store = FaceEmbeddingStore(config.faces_dir)
        self.logger = CsvEventLogger(config.logs_dir / "access_log.csv")

        self.known_embeddings: Dict[str, np.ndarray] = self.store.load_embeddings()

        self.cap = None
        self._open_camera()
        self.enrollment_active = False

        self.frame_count = 0
        self.last_draw_results: List[DrawResult] = []
        self.last_logged_at: Dict[str, float] = {}
        self.last_authorized_publish_at = 0.0
        self.last_live_publish_at = 0.0

        self.video_label = tk.Label(root, bg="#1f1f1f")
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        self.status_label = tk.Label(
            root,
            text="STATUS: READY",
            fg="#ffffff",
            bg="#2b2b2b",
            font=("Segoe UI", 14, "bold"),
            pady=8,
        )
        self.status_label.pack(fill=tk.X, padx=12)

        controls = tk.Frame(root, pady=8)
        controls.pack(fill=tk.X)

        tk.Button(
            controls,
            text="Enroll Person",
            command=self.on_enroll_person,
            width=18,
            bg="#0b7a75",
            fg="white",
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            controls,
            text="Refresh Database",
            command=self.reload_embeddings,
            width=18,
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            controls,
            text="Open Local Dashboard",
            command=self.open_local_dashboard,
            width=20,
            bg="#1f4f87",
            fg="white",
        ).pack(side=tk.LEFT, padx=6)

        tk.Button(
            controls,
            text="Quit",
            command=self.on_close,
            width=12,
            bg="#8b1e1e",
            fg="white",
        ).pack(side=tk.RIGHT, padx=6)

        self.info_label = tk.Label(
            root,
            text="Threshold: {:.2f} | Known Faces: {}".format(
                self.config.similarity_threshold, len(self.known_embeddings)
            ),
            anchor="w",
            padx=12,
            pady=6,
        )
        self.info_label.pack(fill=tk.X)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.update_loop()

    def _open_camera(self) -> None:
        self.cap = cv2.VideoCapture(self.config.camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)

    def _close_camera(self) -> None:
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()

    def reload_embeddings(self) -> None:
        self.known_embeddings = self.store.load_embeddings()
        self.info_label.config(
            text="Threshold: {:.2f} | Known Faces: {}".format(
                self.config.similarity_threshold, len(self.known_embeddings)
            )
        )

    def on_enroll_person(self) -> None:
        person_name = simpledialog.askstring("Enroll", "Person name:", parent=self.root)
        if not person_name:
            return

        target_count = simpledialog.askinteger(
            "Enroll",
            "Number of images (15-20 recommended):",
            parent=self.root,
            minvalue=5,
            maxvalue=40,
            initialvalue=self.config.enroll_default_images,
        )
        if not target_count:
            return

        self.status_label.config(text="STATUS: ENROLLMENT IN PROGRESS", bg="#745500")
        self.root.update_idletasks()

        self.enrollment_active = True
        self._close_camera()
        result = enroll_person(person_name, self.config, target_count=target_count)
        self._open_camera()
        self.enrollment_active = False
        self.reload_embeddings()

        if result.get("ok") == "true":
            self.status_label.config(text="STATUS: READY", bg="#2b2b2b")
            messagebox.showinfo("Enrollment", result.get("message", "Enrollment complete."))
        else:
            self.status_label.config(text="STATUS: READY", bg="#2b2b2b")
            messagebox.showerror("Enrollment", result.get("message", "Enrollment failed."))

    def open_local_dashboard(self) -> None:
        if not self.dashboard_server.start():
            messagebox.showerror(
                "Dashboard",
                "Unable to start local dashboard server.\n"
                f"Error: {self.dashboard_server.last_error}",
            )
            return
        webbrowser.open_new_tab(self.dashboard_server.url)

    @staticmethod
    def _fit_to_aspect_ratio(face_crop: np.ndarray, width_ratio: int = 4, height_ratio: int = 3) -> np.ndarray:
        h, w = face_crop.shape[:2]
        if h == 0 or w == 0:
            return face_crop

        target_ratio = width_ratio / height_ratio
        current_ratio = w / h

        if current_ratio > target_ratio:
            new_h = int(round(w / target_ratio))
            pad_total = max(0, new_h - h)
            top = pad_total // 2
            bottom = pad_total - top
            return cv2.copyMakeBorder(face_crop, top, bottom, 0, 0, cv2.BORDER_CONSTANT, value=(18, 30, 42))

        new_w = int(round(h * target_ratio))
        pad_total = max(0, new_w - w)
        left = pad_total // 2
        right = pad_total - left
        return cv2.copyMakeBorder(face_crop, 0, 0, left, right, cv2.BORDER_CONSTANT, value=(18, 30, 42))

    def _publish_authorized_event(self, name: str, similarity: float, face_crop: np.ndarray) -> None:
        now = time.time()
        if now - self.last_authorized_publish_at < 1.0:
            return
        self.last_authorized_publish_at = now

        snapshot_path = self.config.dashboard_dir / "latest_authorized.jpg"
        metadata_path = self.config.dashboard_dir / "latest_authorized.json"
        events_file = self.config.dashboard_events_file
        events_dir = self.config.dashboard_events_dir

        prepared = self._fit_to_aspect_ratio(face_crop)
        prepared = cv2.resize(prepared, (640, 480), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(snapshot_path), prepared)

        stamp = datetime.now()
        date_str = stamp.strftime("%Y-%m-%d")
        time_str = stamp.strftime("%H:%M:%S")
        event_file = f"capture_{stamp.strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        event_path = events_dir / event_file
        cv2.imwrite(str(event_path), prepared)

        payload = {
            "name": name,
            "status": "AUTHORIZED",
            "similarity": round(float(similarity), 4),
            "timestamp": time_str,
            "date": date_str,
            "location": self.config.gate_location,
            "has_image": True,
        }
        metadata_path.write_text(json.dumps(payload), encoding="utf-8")

        events: List[dict] = []
        if events_file.exists():
            try:
                events = json.loads(events_file.read_text(encoding="utf-8"))
            except Exception:
                events = []

        events.insert(
            0,
            {
                "name": name,
                "status": "AUTHORIZED",
                "similarity": round(float(similarity), 4),
                "timestamp": time_str,
                "date": date_str,
                "location": self.config.gate_location,
                "file": event_file,
            },
        )

        max_events = 25
        for stale in events[max_events:]:
            stale_file = stale.get("file")
            if stale_file:
                stale_path = events_dir / stale_file
                if stale_path.exists() and stale_path.is_file():
                    stale_path.unlink(missing_ok=True)

        events = events[:max_events]
        events_file.write_text(json.dumps(events), encoding="utf-8")

    def _publish_live_frame(self, output_frame: np.ndarray) -> None:
        now = time.time()
        if now - self.last_live_publish_at < 0.15:
            return
        self.last_live_publish_at = now

        live_path = self.config.dashboard_live_frame_file
        resized = cv2.resize(output_frame, (640, 480), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(live_path), resized)

    def _log_if_needed(self, key: str, name: str, status: str, similarity: float) -> None:
        now = time.time()
        if now - self.last_logged_at.get(key, 0) < 2.0:
            return
        self.last_logged_at[key] = now
        self.logger.log_event(name=name, status=status, similarity=similarity)

    def _recognize_faces(self, frame: np.ndarray) -> List[DrawResult]:
        draw_results: List[DrawResult] = []
        unauthorized_seen = False

        boxes = self.detector.detect(frame, max_faces=self.config.max_faces)
        for idx, (x1, y1, x2, y2) in enumerate(boxes):
            crop = frame[y1:y2, x1:x2]
            embedding = self.embedder.extract_embedding(crop)

            name = "unknown"
            similarity = 0.0
            status = "UNAUTHORIZED"
            color = (0, 0, 255)

            if embedding is not None and self.known_embeddings:
                match_name, score = best_match(embedding, self.known_embeddings)
                if match_name is not None:
                    name = match_name
                    similarity = score
                    if is_authorized(score, self.config.similarity_threshold):
                        status = "AUTHORIZED"
                        color = (0, 200, 0)
                        if crop.size > 0:
                            self._publish_authorized_event(name=match_name, similarity=score, face_crop=crop)
                    else:
                        status = "UNAUTHORIZED"

            if status == "UNAUTHORIZED":
                unauthorized_seen = True

            draw_results.append(((x1, y1, x2, y2), name, status, similarity, color))
            log_key = f"{idx}:{name}:{status}"
            self._log_if_needed(log_key, name, status, similarity)

        if unauthorized_seen:
            self.status_label.config(text="STATUS: UNAUTHORIZED DETECTED", bg="#8b1e1e")
        else:
            self.status_label.config(text="STATUS: AUTHORIZED / READY", bg="#1d5d1d")

        return draw_results

    @staticmethod
    def _draw_overlays(frame: np.ndarray, results: List[DrawResult]) -> np.ndarray:
        canvas = frame.copy()
        for (x1, y1, x2, y2), name, status, similarity, color in results:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            text = f"{name} | {status} | {similarity:.2f}"
            cv2.putText(
                canvas,
                text,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
        return canvas

    def update_loop(self) -> None:
        if self.enrollment_active:
            self.root.after(self.config.ui_refresh_ms, self.update_loop)
            return

        if self.cap is None or not self.cap.isOpened():
            self._open_camera()

        ok, frame = self.cap.read()
        if not ok:
            self.root.after(self.config.ui_refresh_ms, self.update_loop)
            return

        self.frame_count += 1
        if self.frame_count % self.config.process_every_n_frames == 0:
            self.last_draw_results = self._recognize_faces(frame)

        output_frame = self._draw_overlays(frame, self.last_draw_results)
        self._publish_live_frame(output_frame)
        rgb = cv2.cvtColor(output_frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=image)

        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.root.after(self.config.ui_refresh_ms, self.update_loop)

    def on_close(self) -> None:
        self._close_camera()
        self.detector.close()
        self.dashboard_server.stop()
        cv2.destroyAllWindows()
        if self.root.winfo_exists():
            self.root.destroy()

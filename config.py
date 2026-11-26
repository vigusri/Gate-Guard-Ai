from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class AppConfig:
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    process_every_n_frames: int = 2
    max_faces: int = 3

    detection_confidence: float = 0.5
    similarity_threshold: float = 0.5

    ui_refresh_ms: int = 20
    enroll_default_images: int = 20
    min_enroll_face_size: int = 80
    min_blur_score: float = 80.0
    min_brightness: float = 40.0
    max_brightness: float = 220.0
    gate_location: str = "Main Gate"
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8088

    faces_dir: Path = BASE_DIR / "data" / "faces"
    captures_dir: Path = BASE_DIR / "data" / "captures"
    logs_dir: Path = BASE_DIR / "data" / "logs"
    dashboard_dir: Path = BASE_DIR / "data" / "dashboard"
    dashboard_events_dir: Path = BASE_DIR / "data" / "dashboard" / "events"
    dashboard_events_file: Path = BASE_DIR / "data" / "dashboard" / "events.json"
    dashboard_live_frame_file: Path = BASE_DIR / "data" / "dashboard" / "live_frame.jpg"


CONFIG = AppConfig()


def ensure_directories(config: AppConfig = CONFIG) -> None:
    config.faces_dir.mkdir(parents=True, exist_ok=True)
    config.captures_dir.mkdir(parents=True, exist_ok=True)
    config.logs_dir.mkdir(parents=True, exist_ok=True)
    config.dashboard_dir.mkdir(parents=True, exist_ok=True)
    config.dashboard_events_dir.mkdir(parents=True, exist_ok=True)

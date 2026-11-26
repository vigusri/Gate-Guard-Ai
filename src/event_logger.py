import csv
from datetime import datetime
from pathlib import Path


class CsvEventLogger:
    def __init__(self, log_file: Path) -> None:
        self.log_file = log_file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    def _ensure_header(self) -> None:
        if self.log_file.exists() and self.log_file.stat().st_size > 0:
            return
        with self.log_file.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(["timestamp", "name", "status", "similarity"])

    def log_event(self, name: str, status: str, similarity: float) -> None:
        with self.log_file.open("a", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(
                [
                    datetime.now().isoformat(timespec="seconds"),
                    name,
                    status,
                    f"{similarity:.4f}",
                ]
            )

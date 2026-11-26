import csv
import tempfile
import unittest
from pathlib import Path

from src.event_logger import CsvEventLogger


class EventLoggerTests(unittest.TestCase):
    def test_logger_creates_header_and_writes_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "access_log.csv"
            logger = CsvEventLogger(log_path)
            logger.log_event(name="vignesh", status="AUTHORIZED", similarity=0.8123)

            self.assertTrue(log_path.exists())
            with log_path.open("r", newline="", encoding="utf-8") as fp:
                rows = list(csv.reader(fp))

            self.assertEqual(rows[0], ["timestamp", "name", "status", "similarity"])
            self.assertEqual(rows[1][1], "vignesh")
            self.assertEqual(rows[1][2], "AUTHORIZED")
            self.assertEqual(rows[1][3], "0.8123")


if __name__ == "__main__":
    unittest.main()

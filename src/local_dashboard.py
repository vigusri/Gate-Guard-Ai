import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Optional
from urllib.parse import urlparse


class LocalDashboardServer:
    def __init__(
        self,
        host: str,
        port: int,
        metadata_path: Path,
        snapshot_path: Path,
        live_frame_path: Path,
        events_file_path: Path,
        events_dir_path: Path,
    ) -> None:
        self.host = host
        self.port = port
        self.metadata_path = metadata_path
        self.snapshot_path = snapshot_path
        self.live_frame_path = live_frame_path
        self.events_file_path = events_file_path
        self.events_dir_path = events_dir_path
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[Thread] = None
        self._last_error: Optional[str] = None

    def start(self) -> bool:
        if self._httpd is not None:
            return True

        metadata_path = self.metadata_path
        snapshot_path = self.snapshot_path
        live_frame_path = self.live_frame_path
        events_file_path = self.events_file_path
        events_dir_path = self.events_dir_path

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parsed = urlparse(self.path)

                if parsed.path == "/":
                    self._send_html(self._html_page())
                    return

                if parsed.path == "/api/latest":
                    payload = {
                        "name": "-",
                        "status": "NO DATA",
                        "similarity": 0.0,
                        "timestamp": "-",
                        "date": "-",
                        "location": "Main Gate",
                        "has_image": snapshot_path.exists(),
                    }
                    if metadata_path.exists():
                        try:
                            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
                        except Exception:
                            pass
                    self._send_json(payload)
                    return

                if parsed.path == "/api/events":
                    payload = []
                    if events_file_path.exists():
                        try:
                            payload = json.loads(events_file_path.read_text(encoding="utf-8"))
                        except Exception:
                            payload = []
                    self._send_json(payload)
                    return

                if parsed.path == "/live.jpg":
                    if live_frame_path.exists():
                        self._send_jpeg(live_frame_path)
                        return
                    if snapshot_path.exists():
                        self._send_jpeg(snapshot_path)
                        return
                    self.send_response(204)
                    self.end_headers()
                    return

                if parsed.path == "/snapshot.jpg":
                    if not snapshot_path.exists():
                        self.send_error(404, "No snapshot available")
                        return
                    self._send_jpeg(snapshot_path)
                    return

                if parsed.path.startswith("/captures/"):
                    file_name = parsed.path.replace("/captures/", "", 1)
                    file_path = events_dir_path / file_name
                    if not file_name or not file_path.exists() or not file_path.is_file():
                        self.send_error(404, "Not found")
                        return
                    self._send_jpeg(file_path)
                    return

                self.send_error(404, "Not found")

            def _send_jpeg(self, image_path: Path) -> None:
                data = image_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _send_json(self, payload: dict | list) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_html(self, html: str) -> None:
                body = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _html_page(self) -> str:
                return """<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"UTF-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
  <title>Gate Guard Dashboard</title>
  <style>
    :root {
      --bg: #f2f3f7;
      --card: #ffffff;
      --line: #d5dae6;
      --text: #111827;
      --muted: #6b7280;
      --accent: #0f8f45;
    }
    body {
      margin: 0;
      font-family: \"Segoe UI\", Tahoma, Geneva, Verdana, sans-serif;
      color: var(--text);
      background: var(--bg);
      min-height: 100vh;
    }
    .wrap {
      max-width: 1100px;
      margin: 24px auto;
      padding: 0 16px;
    }
    .frame {
      background: var(--card);
      border: 2px solid #aeb6c8;
      border-radius: 10px;
      padding: 14px;
    }
    .head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 10px;
    }
    .title {
      font-size: 22px;
      font-weight: 700;
    }
    .toolbar {
      color: var(--muted);
      font-size: 14px;
    }
    .grid {
      display: grid;
      grid-template-columns: 300px 1fr;
      gap: 18px;
    }
    .photo-box {
      border: 2px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
      margin-bottom: 14px;
      background: #f8fafc;
    }
    .photo-title {
      font-size: 13px;
      color: var(--muted);
      padding: 6px 8px;
      border-bottom: 1px solid var(--line);
    }
    .photo {
      width: 100%;
      aspect-ratio: 4 / 3;
      object-fit: cover;
      display: block;
      background: #e5e7eb;
    }
    .meta-panel {
      border: 2px solid var(--line);
      border-radius: 8px;
      padding: 10px;
      background: #fcfcfd;
    }
    .row {
      display: flex;
      justify-content: space-between;
      margin: 8px 0;
      gap: 10px;
    }
    .k {
      color: var(--muted);
      font-size: 13px;
    }
    .v {
      font-weight: 700;
      text-align: right;
    }
    .status-ok { color: var(--accent); }
    .list {
      margin-top: 14px;
      display: grid;
      gap: 10px;
      max-height: 430px;
      overflow: auto;
      padding-right: 4px;
    }
    .item {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 8px;
      background: #fff;
      display: grid;
      grid-template-columns: 92px 1fr;
      gap: 10px;
    }
    .thumb {
      width: 92px;
      aspect-ratio: 4 / 3;
      object-fit: cover;
      border-radius: 6px;
      border: 1px solid var(--line);
      background: #e5e7eb;
    }
    .small {
      font-size: 12px;
      color: var(--muted);
      margin-top: 4px;
    }
    @media (max-width: 760px) {
      .grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class=\"wrap\">
    <div class=\"frame\">
      <div class=\"head\">
        <div class=\"title\">Dashboard Of Gate Guard</div>
        <div class=\"toolbar\">Login | Sign up</div>
      </div>
      <div class=\"grid\">
        <div>
          <div class=\"photo-box\">
            <div class=\"photo-title\">Live Camera</div>
            <img id=\"live\" class=\"photo\" alt=\"Live camera\" />
          </div>
          <div class=\"photo-box\">
            <div class=\"photo-title\">Latest Perfect Frame</div>
            <img id=\"snap\" class=\"photo\" alt=\"Latest capture\" />
          </div>
        </div>
        <div>
          <div class=\"meta-panel\">
            <div class=\"row\"><span class=\"k\">Name</span><span id=\"name\" class=\"v\">-</span></div>
            <div class=\"row\"><span class=\"k\">Status</span><span id=\"status\" class=\"v\">NO DATA</span></div>
            <div class=\"row\"><span class=\"k\">Similarity</span><span id=\"sim\" class=\"v\">0.00</span></div>
            <div class=\"row\"><span class=\"k\">Timestamp</span><span id=\"time\" class=\"v\">-</span></div>
            <div class=\"row\"><span class=\"k\">Date</span><span id=\"date\" class=\"v\">-</span></div>
            <div class=\"row\"><span class=\"k\">Place</span><span id=\"loc\" class=\"v\">Main Gate</span></div>
          </div>
          <div class=\"list\" id=\"events\"></div>
        </div>
      </div>
    </div>
  </div>
  <script>
    async function refreshData() {
      try {
        const response = await fetch('/api/latest');
        const data = await response.json();
        document.getElementById('name').textContent = data.name || '-';
        const statusEl = document.getElementById('status');
        statusEl.textContent = data.status || 'NO DATA';
        statusEl.className = 'v ' + ((data.status === 'AUTHORIZED') ? 'status-ok' : '');
        document.getElementById('sim').textContent = Number(data.similarity || 0).toFixed(3);
        document.getElementById('time').textContent = data.timestamp || '-';
        document.getElementById('date').textContent = data.date || '-';
        document.getElementById('loc').textContent = data.location || 'Main Gate';

        document.getElementById('live').src = '/live.jpg?t=' + Date.now();
        if (data.has_image) {
          document.getElementById('snap').src = '/snapshot.jpg?t=' + Date.now();
        }

        const evRes = await fetch('/api/events');
        const events = await evRes.json();
        const list = document.getElementById('events');
        list.innerHTML = events.map((ev) => `
          <div class=\"item\">
            <img class=\"thumb\" src=\"/captures/${ev.file}?t=${Date.now()}\" alt=\"capture\" />
            <div>
              <div><strong>${ev.name}</strong> (${ev.status})</div>
              <div class=\"small\">Time: ${ev.timestamp}</div>
              <div class=\"small\">Date: ${ev.date}</div>
              <div class=\"small\">Place: ${ev.location}</div>
            </div>
          </div>
        `).join('');
      } catch (e) {
        console.error('dashboard refresh error', e);
      }
    }
    refreshData();
    setInterval(refreshData, 1200);
  </script>
</body>
</html>
"""

            def log_message(self, fmt: str, *args) -> None:
                return

        try:
            self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        except Exception as exc:
            self._last_error = str(exc)
            self._httpd = None
            self._thread = None
            return False

        self._thread = Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        self._last_error = None
        return True

    def stop(self) -> None:
        if self._httpd is None:
            return
        self._httpd.shutdown()
        self._httpd.server_close()
        self._httpd = None
        self._thread = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

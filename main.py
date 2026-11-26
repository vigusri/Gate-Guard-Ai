import tkinter as tk

from config import CONFIG, ensure_directories
from src.local_dashboard import LocalDashboardServer
from ui.dashboard import GateGuardDashboard


def main() -> None:
    ensure_directories(CONFIG)
    server = LocalDashboardServer(
        host=CONFIG.dashboard_host,
        port=CONFIG.dashboard_port,
        metadata_path=CONFIG.dashboard_dir / "latest_authorized.json",
        snapshot_path=CONFIG.dashboard_dir / "latest_authorized.jpg",
        live_frame_path=CONFIG.dashboard_live_frame_file,
        events_file_path=CONFIG.dashboard_events_file,
        events_dir_path=CONFIG.dashboard_events_dir,
    )
    if not server.start():
        print(f"Warning: local dashboard server failed to start: {server.last_error}")

    root = tk.Tk()
    GateGuardDashboard(root, CONFIG, dashboard_server=server)
    try:
        root.mainloop()
    finally:
        server.stop()


if __name__ == "__main__":
    main()

"""
GestureInvisibility - Local Web Browser Streaming & Interactive Control Module
==============================================================================
Provides a lightweight, zero-dependency HTTP server that streams the live OpenCV
dashboard directly to your web browser (Chrome, Edge, Firefox) AND provides
interactive controls (Capture Background, Toggle Invisibility, Switch Views,
Thumbnail Preview) directly from the browser page.
"""

import http.server
import json
import logging
import queue
import socketserver
import threading
import time
from typing import Any, List, Optional
import urllib.parse

import cv2
import numpy as np

logger = logging.getLogger("WebStreamer")


class StreamingHandler(http.server.BaseHTTPRequestHandler):
    """HTTP request handler providing an HTML interactive dashboard and an MJPEG video stream."""

    server_ref: Optional["WebStreamer"] = None

    def log_message(self, format: str, *args) -> None:
        """Suppress noisy HTTP access logging in the terminal."""
        return

    def do_GET(self) -> None:
        """Handle HTTP GET requests."""
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        if path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>GestureInvisibility — Live Video Dashboard</title>
    <style>
        * { box-sizing: border-box; }
        body {
            margin: 0;
            padding: 16px;
            background-color: #0f1117;
            color: #e0e0e0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            text-align: center;
        }
        h1 {
            color: #00ff88;
            margin: 0 0 6px 0;
            font-size: 1.6rem;
            letter-spacing: -0.5px;
        }
        .subtitle {
            color: #8892b0;
            margin: 0 0 16px 0;
            font-size: 0.9rem;
        }
        .stream-card {
            display: inline-block;
            background: #161b22;
            padding: 12px;
            border-radius: 12px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.7);
            border: 1px solid #30363d;
            max-width: 98vw;
        }
        img.video-feed {
            width: 100%;
            max-width: 1280px;
            max-height: 65vh;
            border-radius: 8px;
            display: block;
            margin: 0 auto;
            background: #000;
        }
        .controls-toolbar {
            margin-top: 14px;
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            gap: 10px;
        }
        .btn {
            background: #21262d;
            color: #c9d1d9;
            border: 1px solid #30363d;
            padding: 10px 18px;
            border-radius: 8px;
            font-size: 0.95rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.15s ease-in-out;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }
        .btn:hover {
            transform: translateY(-1px);
        }
        .btn-capture {
            background: #238636;
            color: #ffffff;
            border-color: #2ea043;
            box-shadow: 0 2px 8px rgba(35, 134, 54, 0.4);
        }
        .btn-capture:hover { background: #2ea043; }
        .btn-view {
            background: #1f6feb;
            color: #ffffff;
            border-color: #388bfd;
        }
        .btn-view:hover { background: #388bfd; }
        .btn-invis {
            background: #8957e5;
            color: #ffffff;
            border-color: #a371f7;
        }
        .btn-invis:hover { background: #a371f7; }
        .btn-delete {
            background: rgba(248, 81, 73, 0.15);
            color: #f85149;
            border-color: #f85149;
        }
        .btn-delete:hover {
            background: #b62324;
            color: #ffffff;
        }
        
        .status-bar {
            margin-top: 14px;
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
        }
        .status-pill {
            padding: 6px 14px;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 700;
            letter-spacing: 0.3px;
        }
        .pill-missing {
            background: rgba(248, 81, 73, 0.15);
            color: #f85149;
            border: 1px solid #f85149;
            animation: pulse-red 2s infinite;
        }
        .pill-captured {
            background: rgba(46, 160, 67, 0.15);
            color: #3fb950;
            border: 1px solid #3fb950;
        }
        .pill-invis-on {
            background: rgba(163, 113, 247, 0.2);
            color: #d2a8ff;
            border: 1px solid #a371f7;
        }
        .pill-invis-off {
            background: rgba(110, 118, 129, 0.2);
            color: #8b949e;
            border: 1px solid #30363d;
        }
        .pill-gesture {
            background: rgba(56, 139, 253, 0.15);
            color: #58a6ff;
            border: 1px solid #388bfd;
        }
        .bg-preview-card {
            margin-top: 14px;
            padding: 10px;
            background: #0d1117;
            border-radius: 8px;
            border: 1px solid #21262d;
            display: inline-block;
        }
        .shortcuts-hint {
            margin-top: 12px;
            font-size: 0.82rem;
            color: #6e7681;
        }
        kbd {
            background: #21262d;
            border: 1px solid #30363d;
            border-radius: 4px;
            padding: 2px 6px;
            font-family: monospace;
            color: #c9d1d9;
        }
        @keyframes pulse-red {
            0% { box-shadow: 0 0 0 0 rgba(248, 81, 73, 0.4); }
            70% { box-shadow: 0 0 0 8px rgba(248, 81, 73, 0); }
            100% { box-shadow: 0 0 0 0 rgba(248, 81, 73, 0); }
        }
    </style>
</head>
<body>
    <h1>GestureInvisibility — Live Video Dashboard</h1>
    <div class="subtitle">Real-time Computer Vision: Gesture Recognition & Invisibility Compositing</div>

    <div class="stream-card">
        <img class="video-feed" src="/stream.mjpg" alt="Live Stream" />
        
        <div class="controls-toolbar">
            <button class="btn btn-capture" onclick="sendAction('autowait_capture')">
                📸 Recapture Empty Room (Auto-Wait)
            </button>
            <button class="btn btn-delete" onclick="sendAction('clear')">
                🗑️ Delete Background & Reset
            </button>
            <button class="btn btn-view" onclick="sendAction('view')">
                🖥️ Switch View (Single / 3-Screen)
            </button>
            <button class="btn btn-invis" onclick="sendAction('invisibility')">
                👁️ Force Invisibility Toggle
            </button>
            <button class="btn" style="background: #238636; color: #fff; border-color: #2ea043;" onclick="sendAction('toggle_diagnostics')">
                🧹 Toggle Clean Video (OBS Mode)
            </button>
        </div>

        <div class="status-bar">
            <span id="badge-bg" class="status-pill pill-missing">🔴 Background: MISSING</span>
            <span id="badge-invis" class="status-pill pill-invis-off">Mode: VISIBLE</span>
            <span id="badge-gesture" class="status-pill pill-gesture">Gesture: NO GESTURE</span>
        </div>

        <div class="bg-preview-card" id="bg-preview-box" style="display: none;">
            <div style="font-size: 0.82rem; color: #8892b0; margin-bottom: 6px;">Saved Empty Room Snapshot (What is revealed during invisibility):</div>
            <img id="bg-preview-img" src="/background.jpg" style="max-width: 240px; max-height: 135px; border-radius: 6px; border: 1px solid #30363d;" />
        </div>

        <div class="shortcuts-hint">
            Keyboard Shortcuts: <kbd>B</kbd> Recapture BG | <kbd>C</kbd> Reset BG | <kbd>V</kbd> Switch View | <kbd>D</kbd> Toggle Clean/HUD | <kbd>I</kbd> Toggle Invisibility
        </div>
    </div>

    <script>
        function sendAction(cmd) {
            fetch('/api/action?cmd=' + encodeURIComponent(cmd))
                .then(r => r.json())
                .then(data => console.log('Action dispatched:', data))
                .catch(err => console.error('Failed to dispatch action:', err));
        }

        window.addEventListener('keydown', function(e) {
            const key = e.key.toLowerCase();
            if (key === 'b') {
                sendAction('autowait_capture');
            } else if (key === 'c' || key === 'delete') {
                sendAction('clear');
            } else if (key === 'v') {
                sendAction('view');
            } else if (key === 'd') {
                sendAction('toggle_diagnostics');
            } else if (key === 'i') {
                sendAction('invisibility');
            } else if (key === '+' || key === '=') {
                sendAction('threshold_up');
            } else if (key === '-' || key === '_') {
                sendAction('threshold_down');
            }
        });

        let prevBgState = false;

        setInterval(function() {
            fetch('/api/status')
                .then(r => r.json())
                .then(status => {
                    const badgeBg = document.getElementById('badge-bg');
                    const badgeInvis = document.getElementById('badge-invis');
                    const badgeGesture = document.getElementById('badge-gesture');
                    const bgBox = document.getElementById('bg-preview-box');
                    const bgImg = document.getElementById('bg-preview-img');

                    if (status.has_background) {
                        badgeBg.className = 'status-pill pill-captured';
                        badgeBg.textContent = '🟢 Background: CAPTURED (Ready!)';
                        bgBox.style.display = 'inline-block';
                        if (!prevBgState) {
                            bgImg.src = '/background.jpg?t=' + Date.now();
                        }
                    } else {
                        badgeBg.className = 'status-pill pill-missing';
                        badgeBg.textContent = '🔴 Background: NOT CAPTURED (Click "Capture Empty Room")';
                        bgBox.style.display = 'none';
                    }
                    prevBgState = status.has_background;

                    if (status.invis_status.includes('INVISIBLE')) {
                        badgeInvis.className = 'status-pill pill-invis-on';
                        badgeInvis.textContent = '✨ Mode: ' + status.invis_status;
                    } else {
                        badgeInvis.className = 'status-pill pill-invis-off';
                        badgeInvis.textContent = 'Mode: VISIBLE';
                    }

                    badgeGesture.textContent = 'Gesture: ' + status.gesture_status;
                })
                .catch(err => {});
        }, 800);
    </script>
</body>
</html>
"""
            self.wfile.write(html_content.encode("utf-8"))

        elif path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()

            try:
                while True:
                    if self.server_ref and self.server_ref.current_frame is not None:
                        frame = self.server_ref.current_frame
                        success, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if success:
                            self.wfile.write(b"--FRAME\r\n")
                            self.send_header("Content-Type", "image/jpeg")
                            self.send_header("Content-Length", str(len(jpeg)))
                            self.end_headers()
                            self.wfile.write(jpeg.tobytes())
                            self.wfile.write(b"\r\n")
                    time.sleep(0.033)  # ~30 FPS streaming rate
            except (ConnectionResetError, BrokenPipeError):
                pass
            except Exception as e:
                logger.debug("Streaming client disconnected: %s", e)

        elif path == "/background.jpg":
            if (
                self.server_ref
                and self.server_ref.background_manager
                and self.server_ref.background_manager.has_background
            ):
                bg = self.server_ref.background_manager.get_background()
                if bg is not None:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    _, jpeg = cv2.imencode(".jpg", bg, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    self.wfile.write(jpeg.tobytes())
                    return
            self.send_error(404)

        elif path == "/api/action":
            query_params = urllib.parse.parse_qs(parsed_url.query)
            cmd = query_params.get("cmd", [""])[0]

            if self.server_ref and cmd:
                self.server_ref.command_queue.put(cmd)
                logger.info("Received web action: '%s'", cmd)

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok", "cmd": cmd}).encode("utf-8"))

        elif path == "/api/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            status_obj = self.server_ref.status_data if self.server_ref else {}
            self.wfile.write(json.dumps(status_obj).encode("utf-8"))

        else:
            self.send_error(404)


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """Threaded HTTP server to handle multiple concurrent browser connections."""

    allow_reuse_address = True
    daemon_threads = True


class WebStreamer:
    """Manages the background HTTP MJPEG streaming server and web control interface."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5000) -> None:
        """Initialize WebStreamer.

        Args:
            host: Interface to bind (default 127.0.0.1).
            port: Port number (default 5000).
        """
        self.host = host
        self.port = port
        self.current_frame: Optional[np.ndarray] = None
        self.command_queue: queue.Queue = queue.Queue()
        self.background_manager: Any = None
        self.status_data = {
            "has_background": False,
            "invis_status": "VISIBLE",
            "gesture_status": "NO GESTURE",
            "view_mode": "triptych",
        }
        self._lock = threading.Lock()
        self._server: Optional[ThreadedHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def update_frame(self, frame: np.ndarray) -> None:
        """Update the latest frame to be served to browser clients."""
        with self._lock:
            self.current_frame = frame.copy()

    def update_status(
        self,
        has_background: bool,
        invis_status: str,
        gesture_status: str,
        view_mode: str,
    ) -> None:
        """Update status dictionary served via /api/status."""
        self.status_data = {
            "has_background": has_background,
            "invis_status": invis_status,
            "gesture_status": gesture_status,
            "view_mode": view_mode,
        }

    def get_pending_commands(self) -> List[str]:
        """Retrieve and drain all pending action commands sent from the web browser."""
        cmds = []
        while not self.command_queue.empty():
            try:
                cmds.append(self.command_queue.get_nowait())
            except queue.Empty:
                break
        return cmds

    def start(self) -> bool:
        """Start the background HTTP server."""
        try:
            StreamingHandler.server_ref = self
            self._server = ThreadedHTTPServer((self.host, self.port), StreamingHandler)
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
            logger.info("Web browser streaming server active at: http://%s:%d", self.host, self.port)
            return True
        except Exception as exc:
            logger.warning("Could not start WebStreamer on port %d: %s", self.port, exc)
            self._server = None
            return False

    def stop(self) -> None:
        """Shut down the HTTP server."""
        if self._server is not None:
            logger.info("Shutting down WebStreamer...")
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None

"""
GestureInvisibility - Local Web Browser Streaming Module
========================================================
Provides a lightweight, zero-dependency HTTP server that streams the live OpenCV
dashboard directly to your web browser (Chrome, Edge, Firefox).

Why this is useful:
- In environments where desktop windows are occluded, minimized, or running over
  remote sessions, opening http://localhost:5000 in your browser guarantees
  you can see the live video stream immediately.
"""

import http.server
import logging
import socketserver
import threading
import time
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger("WebStreamer")


class StreamingHandler(http.server.BaseHTTPRequestHandler):
    """HTTP request handler providing an HTML dashboard and an MJPEG video stream."""

    server_ref: Optional["WebStreamer"] = None

    def log_message(self, format: str, *args) -> None:
        """Suppress noisy HTTP access logging in the terminal."""
        return

    def do_GET(self) -> None:
        """Handle HTTP GET requests."""
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>GestureInvisibility - Live Stream</title>
    <style>
        body {
            margin: 0;
            padding: 20px;
            background-color: #121212;
            color: #e0e0e0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            text-align: center;
        }
        h1 {
            color: #00ff88;
            margin-bottom: 5px;
            font-size: 1.8rem;
        }
        p {
            color: #888;
            margin-top: 0;
            font-size: 0.95rem;
        }
        .stream-container {
            display: inline-block;
            margin-top: 10px;
            background: #1e1e1e;
            padding: 10px;
            border-radius: 12px;
            box-shadow: 0 8px 24px rgba(0,0,0,0.6);
            border: 1px solid #333;
        }
        img.video-feed {
            max-width: 95vw;
            max-height: 80vh;
            border-radius: 8px;
            display: block;
        }
        .badge {
            display: inline-block;
            background: #004422;
            color: #00ff88;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.85rem;
            margin-top: 10px;
            font-weight: bold;
        }
    </style>
</head>
<body>
    <h1>GestureInvisibility — Live Video Dashboard</h1>
    <p>Real-time Computer Vision: Gesture Recognition & Person Segmentation</p>
    <div class="stream-container">
        <img class="video-feed" src="/stream.mjpg" alt="Live Stream" />
    </div>
    <div>
        <span class="badge">● LIVE STREAM ACTIVE</span>
    </div>
</body>
</html>
"""
            self.wfile.write(html_content.encode("utf-8"))

        elif self.path == "/stream.mjpg":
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
        else:
            self.send_error(404)


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """Threaded HTTP server to handle multiple concurrent browser connections."""

    allow_reuse_address = True
    daemon_threads = True


class WebStreamer:
    """Manages the background HTTP MJPEG streaming server."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5000) -> None:
        """Initialize WebStreamer.

        Args:
            host: Interface to bind (default 127.0.0.1).
            port: Port number (default 5000).
        """
        self.host = host
        self.port = port
        self.current_frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._server: Optional[ThreadedHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def update_frame(self, frame: np.ndarray) -> None:
        """Update the latest frame to be served to browser clients."""
        with self._lock:
            self.current_frame = frame.copy()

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

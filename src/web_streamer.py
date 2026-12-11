"""
GestureInvisibility - Local Web Browser Streaming & Interactive Control Module
==============================================================================
Provides a high-performance, multi-feed HTTP streaming server and a modern,
classy studio UI at http://localhost:5000.

Features:
- Simultaneous 3-card live display on the same screen:
  1. Live Camera Feed (with gesture tracking)
  2. Person Segmentation Mask (binary AI silhouette)
  3. Actual Output / Invisibility Preview (Google Meet stream)
- Focused, bulletproof controls:
  - 📸 Capture Background (with visual 3-second countdown)
  - ⚡ Snap Instantly (immediate single-frame capture)
  - 🔄 Retake Background (clears old & starts capture countdown)
  - 🗑️ Delete Background (resets background image)
  - 🎚️ AI Sensitivity Slider (for dark/dim rooms)
- Stored background snapshot preview card.
- Reliable, exception-safe JSON status sync via /api/status.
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


def _safe_json_value(v: Any) -> Any:
    """Ensure all values (including NumPy types) serialize safely to JSON."""
    if hasattr(v, "item"):
        return v.item()
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, (np.ndarray, list)):
        return list(v)
    return str(v)


class StreamingHandler(http.server.BaseHTTPRequestHandler):
    """HTTP request handler providing a classy 3-feed dashboard and MJPEG streams."""

    server_ref: Optional["WebStreamer"] = None

    def log_message(self, format: str, *args) -> None:
        """Suppress noisy HTTP access logging in the terminal."""
        return

    def _stream_frame_source(self, source_name: str) -> None:
        """Stream MJPEG frames from the specified frame buffer."""
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
        self.end_headers()

        try:
            while True:
                frame = None
                if self.server_ref is not None:
                    with self.server_ref._lock:
                        if source_name == "live":
                            raw = self.server_ref.frame_live
                        elif source_name == "mask":
                            raw = self.server_ref.frame_mask
                        else:
                            raw = self.server_ref.frame_output

                        if raw is not None:
                            frame = raw.copy()

                if frame is not None:
                    # Convert single-channel mask to 3-channel BGR for JPEG compression
                    if frame.ndim == 2:
                        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

                    success, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if success:
                        self.wfile.write(b"--FRAME\r\n")
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(jpeg)))
                        self.end_headers()
                        self.wfile.write(jpeg.tobytes())
                        self.wfile.write(b"\r\n")
                time.sleep(0.033)  # ~30 FPS
        except (ConnectionResetError, BrokenPipeError):
            pass
        except Exception as e:
            logger.debug("Streaming client disconnected (%s): %s", source_name, e)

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
    <title>GestureInvisibility Studio</title>
    <style>
        :root {
            --bg: #090d16;
            --surface: #111726;
            --surface-elevated: #161e31;
            --border: #1e293b;
            --border-highlight: #334155;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --text-dim: #64748b;
            --accent-emerald: #10b981;
            --accent-violet: #8b5cf6;
            --accent-sky: #0ea5e9;
            --accent-amber: #f59e0b;
            --accent-rose: #f43f5e;
            --radius-lg: 14px;
            --radius-md: 10px;
            --radius-sm: 6px;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }

        body {
            background-color: var(--bg);
            color: var(--text-primary);
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            min-height: 100vh;
            padding: 16px 22px;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }

        /* --- Header Section --- */
        header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 14px;
            padding: 14px 18px;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius-lg);
            box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        }

        .brand-container {
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .brand-icon {
            font-size: 1.8rem;
            width: 42px;
            height: 42px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.2), rgba(139, 92, 246, 0.2));
            border: 1px solid rgba(139, 92, 246, 0.3);
            border-radius: var(--radius-md);
        }

        .brand-title {
            font-size: 1.25rem;
            font-weight: 700;
            letter-spacing: -0.3px;
            color: #ffffff;
        }

        .brand-subtitle {
            font-size: 0.78rem;
            color: var(--text-secondary);
            margin-top: 2px;
        }

        .status-pills {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 10px;
        }

        .pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 6px 14px;
            border-radius: 9999px;
            font-size: 0.8rem;
            font-weight: 700;
            border: 1px solid transparent;
            transition: all 0.2s ease;
        }

        .pill-bg-ready {
            background: rgba(16, 185, 129, 0.15);
            color: #34d399;
            border-color: rgba(16, 185, 129, 0.35);
        }

        .pill-bg-missing {
            background: rgba(244, 63, 94, 0.15);
            color: #fb7185;
            border-color: rgba(244, 63, 94, 0.35);
            animation: pulse-border 2s infinite;
        }

        .pill-invis-on {
            background: rgba(139, 92, 246, 0.25);
            color: #c4b5fd;
            border-color: rgba(139, 92, 246, 0.5);
            box-shadow: 0 0 14px rgba(139, 92, 246, 0.35);
        }

        .pill-invis-off {
            background: rgba(100, 116, 139, 0.15);
            color: #cbd5e1;
            border-color: rgba(100, 116, 139, 0.25);
        }

        .pill-gesture-active {
            background: rgba(14, 165, 233, 0.2);
            color: #38bdf8;
            border-color: rgba(14, 165, 233, 0.45);
            box-shadow: 0 0 10px rgba(14, 165, 233, 0.25);
        }

        .pill-gesture-idle {
            background: rgba(100, 116, 139, 0.12);
            color: var(--text-dim);
            border-color: var(--border);
        }

        /* --- Live Notification Banner --- */
        #notification-banner {
            padding: 12px 18px;
            background: linear-gradient(90deg, rgba(30, 41, 59, 0.95), rgba(15, 23, 42, 0.95));
            border: 1px solid var(--border-highlight);
            border-radius: var(--radius-md);
            font-size: 0.92rem;
            font-weight: 600;
            color: #f1f5f9;
            display: flex;
            align-items: center;
            justify-content: space-between;
            box-shadow: 0 2px 12px rgba(0,0,0,0.25);
            transition: all 0.2s ease;
        }

        #notification-text {
            display: inline-flex;
            align-items: center;
            gap: 10px;
        }

        /* --- Main 3-Video Grid (All on Same Screen) --- */
        .video-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 16px;
            flex: 1;
        }

        @media (max-width: 1024px) {
            .video-grid {
                grid-template-columns: 1fr;
            }
        }

        .video-card {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius-lg);
            overflow: hidden;
            display: flex;
            flex-direction: column;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
            transition: border-color 0.2s ease;
        }

        .video-card:hover {
            border-color: var(--border-highlight);
        }

        .video-card.output-highlight {
            border-color: rgba(139, 92, 246, 0.45);
            box-shadow: 0 8px 30px rgba(139, 92, 246, 0.2);
        }

        .card-header {
            padding: 11px 16px;
            background: var(--surface-elevated);
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .card-title {
            font-size: 0.86rem;
            font-weight: 600;
            color: #e2e8f0;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .card-badge {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            padding: 3px 8px;
            border-radius: var(--radius-sm);
            background: rgba(255, 255, 255, 0.06);
            color: var(--text-secondary);
        }

        .video-viewport {
            background: #000000;
            position: relative;
            aspect-ratio: 16 / 9;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
        }

        .feed-img {
            width: 100%;
            height: 100%;
            object-fit: contain;
            display: block;
        }

        .card-footer {
            padding: 9px 16px;
            background: var(--surface);
            border-top: 1px solid var(--border);
            font-size: 0.78rem;
            color: var(--text-secondary);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        /* --- Minimalist Control Toolbar --- */
        .bottom-section {
            display: flex;
            flex-wrap: wrap;
            gap: 16px;
            align-items: stretch;
        }

        .controls-card {
            flex: 1 1 540px;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius-lg);
            padding: 16px 20px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 12px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        }

        .controls-header-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px;
        }

        .controls-title {
            font-size: 0.82rem;
            font-weight: 700;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .sensitivity-container {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            font-size: 0.78rem;
            color: var(--text-secondary);
        }

        .sensitivity-container input[type="range"] {
            width: 110px;
            cursor: pointer;
        }

        .buttons-group {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
        }

        .btn {
            appearance: none;
            border: 1px solid transparent;
            outline: none;
            font-family: inherit;
            font-size: 0.88rem;
            font-weight: 600;
            padding: 10px 18px;
            border-radius: var(--radius-md);
            cursor: pointer;
            transition: all 0.15s ease-in-out;
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }

        .btn:hover {
            transform: translateY(-1px);
        }

        .btn:active {
            transform: translateY(0);
        }

        .btn-capture {
            background: #059669;
            color: #ffffff;
            border-color: #10b981;
            box-shadow: 0 4px 14px rgba(5, 150, 105, 0.35);
        }

        .btn-capture:hover {
            background: #10b981;
        }

        .btn-snap {
            background: #0284c7;
            color: #ffffff;
            border-color: #38bdf8;
            box-shadow: 0 4px 12px rgba(2, 132, 199, 0.3);
        }

        .btn-snap:hover {
            background: #0ea5e9;
        }

        .btn-retake {
            background: rgba(245, 158, 11, 0.15);
            color: #fbbf24;
            border-color: rgba(245, 158, 11, 0.4);
        }

        .btn-retake:hover {
            background: rgba(245, 158, 11, 0.25);
            color: #fde68a;
        }

        .btn-delete {
            background: rgba(244, 63, 94, 0.12);
            color: #fb7185;
            border-color: rgba(244, 63, 94, 0.35);
        }

        .btn-delete:hover {
            background: #e11d48;
            color: #ffffff;
        }

        /* --- Saved Background Preview Card --- */
        .snapshot-card {
            flex: 0 0 320px;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius-lg);
            padding: 12px 16px;
            display: flex;
            align-items: center;
            gap: 14px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        }

        .thumb-wrapper {
            width: 110px;
            height: 64px;
            background: #000;
            border-radius: var(--radius-sm);
            border: 1px solid var(--border-highlight);
            overflow: hidden;
            flex-shrink: 0;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .thumb-img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            display: block;
        }

        .snapshot-info {
            display: flex;
            flex-direction: column;
            gap: 4px;
        }

        .snapshot-title {
            font-size: 0.82rem;
            font-weight: 600;
            color: #ffffff;
        }

        .snapshot-sub {
            font-size: 0.72rem;
            color: var(--text-dim);
            line-height: 1.3;
        }

        @keyframes pulse-border {
            0% { box-shadow: 0 0 0 0 rgba(244, 63, 94, 0.4); }
            70% { box-shadow: 0 0 0 6px rgba(244, 63, 94, 0); }
            100% { box-shadow: 0 0 0 0 rgba(244, 63, 94, 0); }
        }
    </style>
</head>
<body>

    <!-- Header & Live Status Indicators -->
    <header>
        <div class="brand-container">
            <div class="brand-icon">✌️</div>
            <div>
                <div class="brand-title">GestureInvisibility Studio</div>
                <div class="brand-subtitle">Real-time Computer Vision & Disappearance Controls</div>
            </div>
        </div>

        <div class="status-pills">
            <span id="badge-bg" class="pill pill-bg-missing">🔴 Background: MISSING</span>
            <span id="badge-gesture" class="pill pill-gesture-idle">🖐️ Gesture: NO GESTURE</span>
            <span id="badge-mode" class="pill pill-invis-off">👁️ Mode: VISIBLE</span>
        </div>
    </header>

    <!-- Notification Banner -->
    <div id="notification-banner">
        <span id="notification-text">
            <span>📢</span>
            <span id="notice-msg">Checking background status...</span>
        </span>
        <span style="font-size: 0.78rem; color: var(--text-dim);">OBS Capture: [python.exe]: GestureInvisibility Output</span>
    </div>

    <!-- 3-Video Grid: Everything on the exact same screen -->
    <div class="video-grid">
        <!-- 1. Live Camera Feed -->
        <div class="video-card">
            <div class="card-header">
                <span class="card-title">📷 1. Live Camera Feed</span>
                <span class="card-badge">Webcam 0</span>
            </div>
            <div class="video-viewport">
                <img src="/stream/live.mjpg" alt="Live Camera Feed" class="feed-img" />
            </div>
            <div class="card-footer">
                <span id="card1-status">Hand Skeleton & Gesture Tracking</span>
                <span>720p HD</span>
            </div>
        </div>

        <!-- 2. Person Segmentation Mask -->
        <div class="video-card">
            <div class="card-header">
                <span class="card-title">👤 2. AI Person Segmentation</span>
                <span class="card-badge" style="color: #38bdf8;">MediaPipe AI</span>
            </div>
            <div class="video-viewport">
                <img src="/stream/mask.mjpg" alt="Segmentation Mask" class="feed-img" />
            </div>
            <div class="card-footer">
                <span>Real-time Binary Silhouette Mask</span>
                <span id="card2-thresh">Threshold: 0.42</span>
            </div>
        </div>

        <!-- 3. Actual Output (Google Meet Stream) -->
        <div class="video-card output-highlight">
            <div class="card-header">
                <span class="card-title" style="color: #c4b5fd;">✨ 3. Actual Disappearance Output</span>
                <span class="card-badge" style="background: rgba(139, 92, 246, 0.25); color: #c4b5fd;">Google Meet Feed</span>
            </div>
            <div class="video-viewport">
                <img src="/stream/output.mjpg" alt="Actual Disappearance Output" class="feed-img" />
            </div>
            <div class="card-footer">
                <span id="card3-status" style="font-weight: 600; color: #cbd5e1;">Visible (Normal Video)</span>
                <span>Composite Stream</span>
            </div>
        </div>
    </div>

    <!-- Bottom Controls & Stored Background Snapshot -->
    <div class="bottom-section">
        <!-- Minimal, Classy Controls -->
        <div class="controls-card">
            <div class="controls-header-row">
                <div class="controls-title">Background & Sensitivity Controls</div>
                <div class="sensitivity-container">
                    <span>Segmentation Sensitivity:</span>
                    <input type="range" id="thresh-slider" min="0.15" max="0.75" step="0.05" value="0.42" onchange="sendAction('threshold:' + this.value); document.getElementById('thresh-val').textContent = this.value; document.getElementById('card2-thresh').textContent = 'Threshold: ' + this.value;" />
                    <span id="thresh-val" style="font-weight: 700; color: #38bdf8; width: 32px;">0.42</span>
                </div>
            </div>
            <div class="buttons-group">
                <button class="btn btn-capture" onclick="sendAction('countdown')">
                    📸 Capture Background (3s)
                </button>
                <button class="btn btn-snap" onclick="sendAction('capture_now')">
                    ⚡ Snap Instantly
                </button>
                <button class="btn btn-retake" onclick="sendAction('retake')">
                    🔄 Retake Background
                </button>
                <button class="btn btn-delete" onclick="sendAction('clear')">
                    🗑️ Delete Background
                </button>
            </div>
            <div style="font-size: 0.78rem; color: var(--text-dim);">
                💡 Tip: Click <b>Capture (3s)</b> and step aside for a moment. Once saved, sit back down and raise the <b>Peace Sign (✌️)</b> to disappear in Google Meet!
            </div>
        </div>

        <!-- Stored Background Thumbnail Card -->
        <div class="snapshot-card">
            <div class="thumb-wrapper">
                <img id="bg-thumb" class="thumb-img" src="/background.jpg" onerror="this.style.display='none'; document.getElementById('thumb-placeholder').style.display='block';" onload="this.style.display='block'; document.getElementById('thumb-placeholder').style.display='none';" />
                <span id="thumb-placeholder" style="display: none; font-size: 0.7rem; color: var(--text-dim); text-align: center; padding: 4px;">No BG Stored</span>
            </div>
            <div class="snapshot-info">
                <div class="snapshot-title">Stored Background</div>
                <div class="snapshot-sub">data/captured_background.jpg</div>
                <div style="font-size: 0.72rem; color: #34d399;" id="bg-storage-status">Checking...</div>
            </div>
        </div>
    </div>

    <script>
        function sendAction(cmd) {
            console.log('Dispatching action:', cmd);
            fetch('/api/action?cmd=' + encodeURIComponent(cmd))
                .then(r => r.json())
                .then(data => {
                    console.log('Action response:', data);
                    fetchStatus(); // Immediately refresh status
                })
                .catch(err => console.error('Failed to dispatch action:', err));
        }

        // Keyboard shortcuts support (B = Capture 3s, S = Snap, R = Retake, C = Delete)
        window.addEventListener('keydown', function(e) {
            const key = e.key.toLowerCase();
            if (key === 'b') {
                sendAction('countdown');
            } else if (key === 's') {
                sendAction('capture_now');
            } else if (key === 'r') {
                sendAction('retake');
            } else if (key === 'c' || key === 'delete') {
                sendAction('clear');
            }
        });

        let prevBgState = null;

        function fetchStatus() {
            fetch('/api/status?t=' + Date.now())
                .then(r => r.json())
                .then(status => {
                    const badgeBg = document.getElementById('badge-bg');
                    const badgeGesture = document.getElementById('badge-gesture');
                    const badgeMode = document.getElementById('badge-mode');
                    const card3Status = document.getElementById('card3-status');
                    const bgThumb = document.getElementById('bg-thumb');
                    const bgStorageStatus = document.getElementById('bg-storage-status');
                    const noticeMsg = document.getElementById('notice-msg');
                    const thumbPlaceholder = document.getElementById('thumb-placeholder');

                    // 1. Notification message banner
                    if (status.notification_msg) {
                        noticeMsg.textContent = status.notification_msg;
                    }

                    // 2. Background State
                    if (status.has_background) {
                        badgeBg.className = 'pill pill-bg-ready';
                        badgeBg.textContent = '🟢 Background: STORED';
                        bgStorageStatus.textContent = 'Empty room snapshot ready';
                        bgStorageStatus.style.color = '#34d399';
                        if (prevBgState !== true) {
                            bgThumb.src = '/background.jpg?t=' + Date.now();
                            bgThumb.style.display = 'block';
                            thumbPlaceholder.style.display = 'none';
                        }
                    } else {
                        badgeBg.className = 'pill pill-bg-missing';
                        badgeBg.textContent = '🔴 Background: MISSING';
                        bgStorageStatus.textContent = 'Click "Capture Background"';
                        bgStorageStatus.style.color = '#fb7185';
                        bgThumb.style.display = 'none';
                        thumbPlaceholder.style.display = 'block';
                    }
                    prevBgState = status.has_background;

                    // 3. Gesture Recognition
                    const gest = status.gesture_status || 'NO GESTURE';
                    if (gest.includes('PEACE SIGN') || gest.includes('Victory')) {
                        badgeGesture.className = 'pill pill-gesture-active';
                        badgeGesture.textContent = '✌️ ' + gest;
                    } else {
                        badgeGesture.className = 'pill pill-gesture-idle';
                        badgeGesture.textContent = '🖐️ ' + gest;
                    }

                    // 4. Invisibility / Disappearance Mode
                    const invis = status.invis_status || 'VISIBLE';
                    if (invis.includes('INVISIBLE')) {
                        badgeMode.className = 'pill pill-invis-on';
                        badgeMode.textContent = '✨ ' + invis;
                        card3Status.textContent = '✨ DISAPPEARED (Empty Room Revealed)';
                        card3Status.style.color = '#c4b5fd';
                    } else {
                        badgeMode.className = 'pill pill-invis-off';
                        badgeMode.textContent = '👁️ Mode: VISIBLE';
                        card3Status.textContent = 'Visible (Normal Camera)';
                        card3Status.style.color = '#cbd5e1';
                    }
                })
                .catch(err => {
                    console.debug('Status sync polling failed:', err);
                });
        }

        // Poll every 350ms for smooth real-time badge updates
        setInterval(fetchStatus, 350);
        fetchStatus();
    </script>
</body>
</html>
"""
            self.wfile.write(html_content.encode("utf-8"))

        elif path in ("/obs", "/clean"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            obs_page = """<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>OBS Virtual Camera Clean Feed</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        html, body { width: 100vw; height: 100vh; overflow: hidden; background: #000; }
        img { width: 100%; height: 100%; object-fit: contain; display: block; }
    </style>
</head>
<body>
    <img src="/stream/output.mjpg" alt="Clean Disappearance Stream" />
</body>
</html>"""
            self.wfile.write(obs_page.encode("utf-8"))

        elif path in ("/stream/live.mjpg", "/stream/live"):
            self._stream_frame_source("live")

        elif path in ("/stream/mask.mjpg", "/stream/mask"):
            self._stream_frame_source("mask")

        elif path in ("/stream/output.mjpg", "/stream/output", "/stream.mjpg", "/video_feed"):
            self._stream_frame_source("output")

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
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok", "cmd": cmd}).encode("utf-8"))

        elif path == "/api/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.end_headers()
            try:
                raw_status = self.server_ref.status_data if self.server_ref else {}
                safe_status = {k: _safe_json_value(v) for k, v in raw_status.items()}
                self.wfile.write(json.dumps(safe_status).encode("utf-8"))
            except Exception as exc:
                logger.error("Failed to serialize /api/status payload: %s", exc)
                self.wfile.write(b'{"status":"error"}')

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
        self.frame_live: Optional[np.ndarray] = None
        self.frame_mask: Optional[np.ndarray] = None
        self.frame_output: Optional[np.ndarray] = None
        self.current_frame: Optional[np.ndarray] = None
        self.command_queue: queue.Queue = queue.Queue()
        self.background_manager: Any = None
        self.status_data = {
            "has_background": False,
            "invis_status": "VISIBLE",
            "gesture_status": "NO GESTURE",
            "view_mode": "composite",
            "notification_msg": "",
            "is_room_empty": False,
            "threshold": 0.42,
        }
        self._lock = threading.Lock()
        self._server: Optional[ThreadedHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def update_frames(
        self,
        live: np.ndarray,
        mask: np.ndarray,
        output: np.ndarray,
    ) -> None:
        """Update individual feed frames to be served to browser clients."""
        with self._lock:
            self.frame_live = live.copy() if live is not None else None
            self.frame_mask = mask.copy() if mask is not None else None
            self.frame_output = output.copy() if output is not None else None
            self.current_frame = self.frame_output

    def update_frame(self, frame: np.ndarray) -> None:
        """Update single/dashboard frame (backward compatibility)."""
        with self._lock:
            self.current_frame = frame.copy()
            if self.frame_output is None:
                self.frame_output = self.current_frame

    def update_status(
        self,
        has_background: bool,
        invis_status: str,
        gesture_status: str,
        view_mode: str = "composite",
        notification_msg: str = "",
        is_room_empty: bool = False,
        threshold: float = 0.42,
    ) -> None:
        """Update status dictionary served via /api/status."""
        with self._lock:
            self.status_data = {
                "has_background": bool(has_background),
                "invis_status": str(invis_status),
                "gesture_status": str(gesture_status),
                "view_mode": str(view_mode),
                "notification_msg": str(notification_msg),
                "is_room_empty": bool(is_room_empty),
                "threshold": float(threshold),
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

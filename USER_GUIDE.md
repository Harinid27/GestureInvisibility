# GestureInvisibility: Step-by-Step User Guide

Welcome to **GestureInvisibility**! This guide walks you through setting up, running, and demonstrating real-time gesture-controlled invisibility in Google Meet.

---

## 1. Before Starting

### A. Close Other Webcam Applications
Webcams on Windows can only be accessed by **one application at a time**.
- Close Zoom, Microsoft Teams, Skype, Discord, or any active browser tabs using your camera.
- If unsure, unplug and replug your external webcam, or reboot your PC.

### B. Verify Windows Camera Permissions
1. Open Windows **Settings** (`Win + I`) → **Privacy & security** → **Camera**.
2. Ensure **Camera access** is turned **ON**.
3. Ensure **Let desktop apps access your camera** is turned **ON**.

### C. Camera Placement and Lighting
- **Keep the camera fixed**: Do not move or tilt the laptop/webcam once set up. The invisibility effect relies on comparing your live feed with a static background image.
- **Stable Lighting**: Avoid pointing your camera directly at an open window where sunlight shifts rapidly. Uniform indoor room lighting yields the best results.

---

## 2. Running the Application

### Step 1: Open PowerShell and Navigate to the Project
Press `Win + X` and choose **Terminal** or **PowerShell**, then run:
```powershell
cd c:\Harini\Disappear_Meet
```

### Step 2: Activate the Python Environment
```powershell
.\.venv\Scripts\Activate.ps1
```
*(You will see `(.venv)` appear at the beginning of your command prompt line).*

### Step 3: Launch GestureInvisibility
Simply run:
```powershell
python main.py
```
*(By default, it launches in **Clean OBS Mode** with diagnostic HUD hidden so the desktop window titled **`GestureInvisibility Output`** is instantly ready for Google Meet and OBS Studio without needing extra flags).*

Open your browser to **`http://localhost:5000`** to view the live studio dashboard showing:
1. **Live Camera Feed** (with hand skeleton)
2. **AI Person Segmentation Mask**
3. **Actual Disappearance Output** (Google Meet preview)

---

## 3. Capturing, Retaking, and Deleting Background

> [!IMPORTANT]
> The application needs to know what your room looks like **without you in it**.

1. **Step out of the camera's view**: Stand or walk outside the camera's view so only the empty chair, desk, and background are visible.
2. **Trigger Capture**:
   - Press **`B`** on your keyboard (or click **`📸 Capture Background`** on `http://localhost:5000`).
3. **Listen for the Chime**:
   - The AI confirms the frame is clear of people, plays a **BEEP!** chime, and saves the empty room to `data/captured_background.jpg`.
4. **Sit back down**: Return to your normal seat in front of the camera.
5. **Retake or Delete Anytime**:
   - To retake: Press **`R`** (or click **`🔄 Retake Background`**).
   - To delete: Press **`C`** (or click **`🗑️ Delete Background`**).

---

## 4. Testing Invisibility Locally

1. **Hold up the Peace Sign (✌️)**:
   - Raise your hand and show a clear two-finger Victory / peace sign with your index and middle fingers.
   - You will hear a high confirmation chime ($1600\text{Hz}$) and your body will vanish! The background behind you is displayed seamlessly.
2. **Hold the Gesture**:
   - Keep your hand up. The invisibility remains rock-solid without flickering.
3. **Lower your hand**:
   - Lower your hand down to your lap or desk.
   - You will hear a return chime ($900\text{Hz}$) and cleanly reappear!
4. **Manual Lock (Optional)**:
   - Press **`I`** on your keyboard to manually lock invisibility ON (useful if you need to step away without holding your hand raised). Press **`I`** again to return to peace-sign gesture control.
5. **Toggle Diagnostics / Clean Mode**:
   - Press **`D`** to show or hide the on-screen diagnostic HUD text.

---

## 5. Connecting to OBS Studio

1. Open **OBS Studio** on your computer (download from [https://obsproject.com/](https://obsproject.com/) if not installed).
2. Under **Scenes** (bottom-left dock), click **`+`** and create a scene called `GestureInvisibility Scene`.
3. Under **Sources** (next dock), click **`+`** → **`Window Capture`**.
4. Name the source `GestureInvisibility Window` and click **OK**.
5. In the Window Capture Properties window:
   - **Window**: Select `[python.exe]: GestureInvisibility Output`.
   - **Capture Method**: Select **`Windows 10 (1903 and up)`** (or `BitBlt`).
   - **Window Match Priority**: Select `Window title must match`.
   - **Capture Cursor**: **Uncheck** this box (so mouse movements aren't visible on your video feed).
6. Click **OK**.
7. Right-click the video canvas in OBS → **Transform** → **Fit to screen** (`Ctrl + F`).
8. In the bottom-right dock (**Controls**), click **`Start Virtual Camera`**.

---

## 6. Selecting OBS Virtual Camera in Google Meet

1. Open your web browser (Google Chrome or Microsoft Edge).
2. Go to **[https://meet.google.com/](https://meet.google.com/)** and click **New meeting** → **Start an instant meeting**.
3. In Google Meet, click the **Three Dots (More options)** at the bottom of the screen → **Settings**.
4. In the Settings window, click **Video** on the left menu.
5. Under **Camera**, click the dropdown and choose **`OBS Virtual Camera`**.
6. Set **Send resolution (maximum)** to **High definition (720p)**.
7. Look at your self-preview in Google Meet:
   - You will see the clean video from GestureInvisibility.
   - Raise your **Peace Sign (✌️)**: You disappear in Google Meet!
   - Lower your hand: You reappear!

---

## 7. Troubleshooting & FAQ

| Problem | Cause | Solution |
| :--- | :--- | :--- |
| **"Failed to open camera index 0"** | Webcam in use by another app | Close Zoom, Teams, browser tabs, or Skype. Unplug and replug the camera. |
| **Notice: "BLOCKED (CAPTURE BG FIRST)"** | Invisibility requested before background was captured | Step aside, press **`B`**, wait for the beep, then sit down. |
| **Disappearance reveals a frozen photo of my face** | You were in front of the camera when capture triggered | Press **`C`** to delete the bad image. Step aside and press **`B`** to recapture an empty room. |
| **OBS Window Capture shows a black box** | Windows capture mode conflict | In OBS Window Capture properties, change **Capture Method** to **`Windows 10 (1903 and up)`**. Do not minimize the `GestureInvisibility Output` window. |
| **Meet does not list "OBS Virtual Camera"** | Virtual Camera not started | In OBS Studio bottom-right dock, click **`Start Virtual Camera`**, then refresh your Google Meet browser tab. |
| **Video looks slightly delayed** | Heavy background CPU tasks | Close heavy background programs. In Google Meet, select 720p resolution. |
| **How do I safely exit?** | Routine shutdown | Click the `GestureInvisibility Output` window and press **`Q`** or **`ESC`**. The camera and AI models will be safely released. |

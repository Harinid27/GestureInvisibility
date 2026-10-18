# GestureInvisibility: Demonstration Checklist & Presentation Script

Use this checklist during your college project viva or live demonstration. It guides you step-by-step through presenting the project smoothly, with a backup plan in case of hardware or network issues.

---

## Pre-Demo Preparation (5 Minutes Before)
- [ ] Ensure all other apps using your webcam are closed (Zoom, Teams, Discord).
- [ ] Ensure OBS Studio is installed and ready to launch.
- [ ] Open PowerShell in `c:\Harini\Disappear_Meet`.
- [ ] Activate your virtual environment: `.\.venv\Scripts\Activate.ps1`.
- [ ] Run the quick automated test to verify code integrity: `pytest tests/test_stage7_integration.py`.

---

## 10-Step Live Demonstration Script

### Step 1: Launch the Application (Clean OBS Mode)
**Action**: Run in PowerShell:
```powershell
python main.py --view composite --clean-output
```
**Talking Point**:  
*"We launch GestureInvisibility in Clean OBS Mode. The application opens a dedicated 1280x720 window titled 'GestureInvisibility Output'. In this mode, diagnostic text and bounding boxes are hidden so that the meeting stream remains clean and professional."*

---

### Step 2: Show Normal Visible Feed
**Action**: Sit in front of the camera.  
**Talking Point**:  
*"By default, the application is in VISIBLE mode. The live webcam feed passes through the computer-vision pipeline with minimal latency (~25ms total inference time)."*

---

### Step 3: Capture the Empty Room Background
**Action**:
1. Stand up and step completely out of camera view.
2. Press **`B`** on the keyboard (or click **`📸 Recapture Empty Room`** on `http://localhost:5000`).
3. Point out the audio **BEEP!** chime and notification.
4. Sit back down in front of the camera.

**Talking Point**:  
*"Before disappearing, the system must know what the room looks like. Our intelligent auto-wait algorithm monitors human pixel occupancy and refuses to capture until it confirms the room is empty, preventing accidental ghosting of the user's face."*

---

### Step 4: Show the Victory / Peace Sign (✌️)
**Action**: Raise your hand clearly in front of the camera and show a two-finger peace sign.  
**Talking Point**:  
*"Now, I present a two-finger peace sign. The MediaPipe hand landmark model extracts 21 3D landmarks, calculates the palm vector, and confirms the gesture using dual-threshold hysteresis."*

---

### Step 5: Demonstrate Full-Body Invisibility
**Action**: Keep holding the peace sign; point at your video tile on screen.  
**Talking Point**:  
*"Notice that my entire body has disappeared, seamlessly replaced by the empty room background behind me! Because we apply Gaussian boundary feathering ($K=5\text{px}$) rather than hard thresholding, the silhouette edges are smooth without jagged pixel artifacts."*

---

### Step 6: Lower Hand and Demonstrate Automatic Restoration
**Action**: Lower your hand to your desk/lap. Listen for the return chime ($900\text{Hz}$).  
**Talking Point**:  
*"When I lower my hand, the temporal grace period ensures there is no abrupt dropout or flickering. After two grace frames, I cleanly reappear in the video feed."*

---

### Step 7: Show Processed Feed in OBS Studio
**Action**:
1. Open OBS Studio.
2. Show the Window Capture source selecting `[python.exe]: GestureInvisibility Output`.
3. Demonstrate that OBS is displaying the processed feed with the invisibility effect, **not** the raw webcam.

**Talking Point**:  
*"OBS Studio captures our dedicated output window using Windows Graphics Capture. This decouples our AI processing from the virtual camera driver and avoids Windows webcam device-lock conflicts."*

---

### Step 8: Show OBS Virtual Camera in Google Meet
**Action**:
1. In OBS, click **`Start Virtual Camera`**.
2. Open Google Meet in Chrome (`meet.google.com`).
3. In **Settings → Video**, show that **OBS Virtual Camera** is selected.
4. Show the peace sign while on the Meet call screen: your video tile in Meet disappears!

**Talking Point**:  
*"Google Meet receives the video stream through OBS Virtual Camera as a standard 720p DirectShow device. Meeting participants see the real-time invisibility effect directly within Google Meet."*

---

### Step 9: Demonstrate Manual Override & Safety Guards
**Action**:
1. Press **`I`** to demonstrate manual invisibility lock (you stay invisible without keeping your hand raised).
2. Press **`I`** again to return to gesture control.
3. (Optional) Press **`D`** to demonstrate toggling the diagnostic HUD overlay on and off.

**Talking Point**:  
*"If a user needs to step away for a longer duration, pressing 'I' locks invisibility ON without holding a hand up. Furthermore, if the background file is missing, the state machine safely refuses to activate invisibility, preventing black screens or unexpected failures."*

---

### Step 10: State One Limitation & One Future Enhancement
**Talking Point**:  
- **Limitation**: *"Because the system uses static image reconstruction, dramatic changes in ambient room lighting (such as direct sunlight shifting) will cause a brightness mismatch with the stored background. Pressing 'B' recalibrates the background."*
- **Future Enhancement**: *"In the future, we plan to implement dynamic histogram matching to automatically adapt the stored background's brightness to live ambient lighting shifts in real time."*

---

## Backup Demonstration Procedures

### Scenario A: Physical Webcam Fails to Open (Device Locked)
1. Run `python test_preview.py` to diagnose which backend is active.
2. Check Task Manager (`Ctrl + Shift + Esc`) and terminate any lingering `python.exe` or `Teams.exe` processes holding the webcam.
3. Relaunch: `python main.py`.

### Scenario B: Room Has Complex Lighting / Background Glitches
1. Press **`C`** on your keyboard to delete the existing background.
2. Step completely out of view.
3. Press **`B`** to trigger auto-wait capture.
4. If small wall shadows still detect as human, press **`+`** once or twice to raise the segmentation confidence threshold from `0.50` to `0.60`.

### Scenario C: No Internet / Offline Presentation
- **Both AI models are pre-downloaded** locally in `models/gesture_recognizer.task` and `models/selfie_segmenter_landscape.tflite`.
- The system runs **100% offline** without any network connection!
- In Google Meet, you can test locally on `https://meet.google.com/` without even admitting other participants.

### Scenario D: OBS Window Capture Shows a Gray/Black Screen
1. In OBS Studio, double-click `GestureInvisibility Window` under Sources.
2. Change **Capture Method** from *Automatic* to **Windows 10 (1903 and up)**.
3. Ensure the `GestureInvisibility Output` window is open on your desktop (not minimized to the taskbar).

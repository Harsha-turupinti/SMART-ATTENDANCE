# Classroom IP Camera Integration & Setup Guide

This guide describes how to connect, configure, test, and troubleshoot physical classroom IP cameras, NVRs (Network Video Recorders), and CCTV streams with the Smart Classroom Attendance System using RTSP (Real-Time Streaming Protocol).

---

## 1. Supported Camera Types & Architecture

The Smart Classroom Attendance System interfaces with camera hardware via OpenCV's FFmpeg backend using the `RTSPCameraProvider` interface ([app/camera/rtsp.py](file:///c:/Users/harsh/OneDrive/Desktop/Smart_Attendance/app/camera/rtsp.py)).

### 1.1 Supported Hardware & Vendors
Any IP camera or streaming device compliant with **ONVIF Profile S** or standard **RTSP/RTP** over TCP/UDP is supported:
- **Hikvision / Hilook**: IP cameras, classroom PTZ domes, and NVR channels.
- **Dahua / Amcrest**: IP fixed cameras, classroom bullet/eyeball cameras, and XVR/NVRs.
- **Axis Communications**: Classroom fixed/panoramic network cameras (M-series, P-series, Q-series).
- **Hanwha Vision (Wisenet)**: Q-series and X-series classroom dome cameras.
- **Uniview (UNV)**: Fixed and motorized zoom classroom cameras.
- **Generic ONVIF IP Cameras**: Any camera providing standard H.264 video over RTSP.
- **RTSP Emulators / Test Servers**: MediaMTX (formerly rtsp-simple-server), v4l2rtspserver, FFmpeg streaming relays.

### 1.2 Recommended Video Stream Specifications
For optimal real-time detection, tracking, and facial recognition without excessive CPU or network saturation:
- **Resolution**: `1280x720` (720p) or `1920x1080` (1080p).
  - *Tip*: Avoid 4K (3840x2160) streams on the primary AI ingest as downscaling and decoding 4K frames introduces significant CPU overhead. If the camera has multiple streams, configure the **substream** or **secondary stream** (typically 720p or 1080p).
- **Codec**: **H.264 (AVC)** Baseline or Main Profile.
  - *Caution*: H.265 (HEVC) may require platform-dependent hardware acceleration and can exhibit higher decoding latency in standard OpenCV builds.
- **Framerate**: **15 to 25 FPS** (sufficient for person tracking without CPU saturation).
- **Bitrate**: Constant Bitrate (CBR) or Variable Bitrate (VBR) between 2 Mbps and 4 Mbps.
- **Keyframe Interval (GOP)**: 1 to 2 seconds (matches 15–30 frames at 15 FPS) for rapid stream recovery.

---

## 2. Obtaining the Stream URL from an Authorized Administrator

Campus and institution cameras are typically protected on dedicated surveillance VLANs and secured with role-based access control.

### 2.1 Requesting Access from IT / Security Infrastructure
Submit a request to your network or CCTV administrator requesting an RTSP read-only stream.

**Sample Request Template:**
> **Subject**: RTSP Read-Only Access Request for Smart Attendance System (Classroom [Room Number])
> 
> Dear Campus IT / Security Team,
> 
> We are deploying the automated classroom attendance recognition system in **Classroom [e.g., Room 204]**. We require read-only RTSP stream access for the classroom camera.
> 
> Requested parameters:
> - **Protocol**: RTSP over TCP (Port 554)
> - **Stream**: H.264 Substream or Mainstream (preferred 720p or 1080p @ 15–25 fps)
> - **Permissions**: Read-only / live view account (no PTZ control or administrative rights required)
> - **Server/Host IP**: Dedicated camera or NVR IP address on the classroom subnet
> 
> Please provide the sanitized RTSP URL format along with dedicated read-only credentials.

### 2.2 Standard Vendor RTSP URL Formats
| Manufacturer | RTSP URL Format | Notes |
| :--- | :--- | :--- |
| **Hikvision / Hilook** | `rtsp://<user>:<pass>@<ip>:554/Streaming/Channels/101` | `101` = Cam 1 Mainstream, `102` = Substream |
| **Dahua / Amcrest** | `rtsp://<user>:<pass>@<ip>:554/cam/realmonitor?channel=1&subtype=0` | `subtype=0` = Main, `subtype=1` = Sub |
| **Axis** | `rtsp://<user>:<pass>@<ip>:554/axis-media/media.amp?videocodec=h264` | Configurable resolution in query params |
| **Hanwha Wisenet** | `rtsp://<user>:<pass>@<ip>:554/profile2/media.smp` | Profile 1 typically main, Profile 2 sub |
| **Uniview (UNV)** | `rtsp://<user>:<pass>@<ip>:554/unicast/c1/s0/live` | `s0` = Main, `s1` = Sub |
| **Generic NVR** | `rtsp://<user>:<pass>@<ip>:554/ch<N>/main/av_stream` | Consult NVR manual for specific path |

---

## 3. Configuring the RTSP Stream

The system provides three flexible, secure methods to configure the stream without hardcoding credentials in repository files.

### 3.1 Method 1: Environment Variables (Recommended for Production & Security)
To protect credentials from being committed to version control, set the stream URL and credentials in your environment:

#### Windows (PowerShell):
```powershell
$env:RTSP_URL = "rtsp://192.168.1.100:554/Streaming/Channels/102"
$env:RTSP_USERNAME = "attendance_viewer"
$env:RTSP_PASSWORD = "StrongReadOnlyPassword123"

python main.py --camera-provider rtsp
```

#### Linux / macOS (Bash):
```bash
export RTSP_URL="rtsp://192.168.1.100:554/Streaming/Channels/102"
export RTSP_USERNAME="attendance_viewer"
export RTSP_PASSWORD="StrongReadOnlyPassword123"

python main.py --camera-provider rtsp
```

The system automatically resolves `RTSP_USERNAME` and `RTSP_PASSWORD`, injecting them securely into the stream connection while guaranteeing that all console logs, exception traces, and metrics mask the password as `***`.

### 3.2 Method 2: Command-Line Flags
You can pass the URL directly via CLI:
```bash
# Specifying stream URL directly
python main.py --camera-provider rtsp --rtsp "rtsp://viewer:pass@192.168.1.100:554/Streaming/Channels/102"

# Or using --camera-source
python main.py --camera-provider rtsp --camera-source "rtsp://192.168.1.100:554/Streaming/Channels/102"
```

### 3.3 Method 3: Configuration File (`configs/default.yaml`)
In `configs/default.yaml`, update the `camera` block:
```yaml
camera:
  provider: "rtsp"
  # URL without credentials (credentials supplied via environment variables)
  source: "rtsp://192.168.1.100:554/Streaming/Channels/102"
  source_id: "classroom_204_camera"
  resolution: [1280, 720]
  fps: 20
  buffer_size: 1
  rtsp_transport: "tcp"          # "tcp" prevents UDP packet drop artifacts
  connect_timeout_seconds: 5.0   # Fast failover if host unreachable
  read_timeout_seconds: 5.0      # Auto-reconnect if stream drops
```

---

## 4. Testing Connectivity

Before running full attendance processing, verify video feed health and low latency.

### 4.1 Step 1: Network Reachability Test
Verify that the host machine can reach the camera and RTSP port 554:

#### Windows (PowerShell):
```powershell
Test-NetConnection -ComputerName 192.168.1.100 -Port 554
```
Expected output: `TcpTestSucceeded : True`

#### Linux:
```bash
nc -zv 192.168.1.100 554
```

### 4.2 Step 2: Standalone Stream Test (Optional)
Test the URL with VLC or FFplay to verify that video renders smoothly:
```bash
ffplay -rtsp_transport tcp "rtsp://viewer:pass@192.168.1.100:554/Streaming/Channels/102"
```

### 4.3 Step 3: Application Preview Mode
Run the attendance application in `--preview` diagnostic mode:
```bash
python main.py --camera-provider rtsp --rtsp "rtsp://viewer:pass@192.168.1.100:554/Streaming/Channels/102" --preview
```
**Verification Checklist:**
- The preview window displays live classroom video.
- The HUD overlay shows:
  - `Camera: classroom_204_camera (1280x720 @ ~20.0 fps)`
  - `Health: STREAMING` (Green status)
  - `Dropped Frames: 0` (or stable low count)
- Latency is immediate (< 200 ms) with no accumulation over time.
- Press `q` or `ESC` to shut down cleanly. Verify that logs state:
  `Camera subsystem stopped cleanly` without hanging threads.

---

## 5. Troubleshooting Common Problems

### 5.1 Connection Timeout / Host Unreachable
- **Symptom**: `CameraConnectionError: Failed to open RTSP stream ... after 5.0s`.
- **Cause**: IP address incorrect, camera offline, or routing blocked between subnets.
- **Remedy**:
  1. Ping the camera IP: `ping 192.168.1.100`.
  2. Confirm the machine is on the same surveillance VLAN or an authorized routing route.
  3. Ensure Windows Defender Firewall or institutional switches allow outbound port 554.

### 5.2 Smearing, Gray Frames, or Torn Video (UDP Packet Drop)
- **Symptom**: Fast movement creates green/gray pixel blocks or tearing across the frame.
- **Cause**: RTSP default transport fell back to UDP, which drops packets under network congestion.
- **Remedy**:
  - The application defaults to `rtsp_transport: "tcp"` in `CameraConfig`, which guarantees lossless frame delivery over TCP. Verify that `rtsp_transport: "tcp"` is set in configuration.

### 5.3 Authentication Errors (401 Unauthorized)
- **Symptom**: `Failed to open RTSP stream` or stream immediately closes after 1 frame.
- **Cause**: Incorrect username/password, or camera requires Digest authentication.
- **Remedy**:
  1. Verify credentials by logging into the camera's web UI.
  2. Check if special characters (e.g., `@`, `:`, `/`, `?`) in the password are interfering with URL parsing. Use `RTSP_USERNAME` and `RTSP_PASSWORD` environment variables to bypass URL encoding issues.
  3. In the camera's web portal, confirm the user has "Live View" permissions and that "RTSP Authentication" is enabled.

### 5.4 Video Lag / Growing Latency Under Heavy AI Load
- **Symptom**: Video preview lags seconds behind real-time activity.
- **Cause**: Video frames accumulating in an unbounded buffer.
- **Remedy**:
  - `RTSPCameraProvider` utilizes `LatestFrameBuffer(maxsize=1, drop_oldest=True)`. The capture thread drops stale frames instantly when the AI processing cycle takes longer than a frame duration, guaranteeing that the pipeline always operates on the most current frame.

### 5.5 Stream Interruption / Network Flapping
- **Symptom**: Logs display `WARNING: RTSP stream lost. Reconnecting in 2.0s (attempt 1/5)...`.
- **Cause**: Switch reboot, Wi-Fi instability, or camera power cycle.
- **Remedy**:
  - The application automatically attempts exponential backoff reconnection (`2s -> 4s -> 8s -> 16s -> 30s`).
  - If the camera recovers within 5 attempts, the state automatically recovers to `STREAMING` without restarting the process.

---

## 6. Switching Back to Local Laptop Webcam

For development, testing, or offline demonstration, you can switch back to the local USB/laptop webcam at any time:

### Command-Line:
```bash
# Default webcam (index 0)
python main.py --camera-provider webcam --camera-source 0 --preview

# Secondary USB camera (index 1)
python main.py --camera-provider webcam --camera-source 1 --preview
```

### Or in `configs/default.yaml`:
```yaml
camera:
  provider: "webcam"
  source: 0
  source_id: "laptop_integrated_webcam"
  resolution: [1280, 720]
  fps: 30
```

---

## 7. Privacy, Security & Credential Precautions

1. **Never Commit Secrets to Version Control**:
   - Never commit camera passwords, internal IPs, or token URLs to Git repositories.
   - Always supply credentials via `RTSP_USERNAME` and `RTSP_PASSWORD` environment variables.
2. **Credential Redaction Guarantee**:
   - The system utilizes `sanitize_rtsp_url()` to strip passwords before logging or displaying error messages.
   - Any URL containing `rtsp://user:secret@host` is redacted to `rtsp://user:***@host` in all log files, CLI outputs, and status health messages.
3. **FERPA and Student Biometric Privacy**:
   - Only authorized institutional surveillance streams should be fed into the attendance pipeline.
   - Ensure camera streams are transmitted over encrypted (RTSPS) or isolated surveillance VLANs to prevent unauthorized packet sniffing.
   - Raw video frames are processed in-memory and discarded by the latest-frame buffer; only biometric embeddings and audit timestamps are retained in accordance with the institution's attendance data retention policy.

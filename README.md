# SteerCV

**SteerCV** is a cross-platform computer-vision virtual steering wheel that turns dual-hand webcam movements into smooth, low-latency analog controller inputs for native desktop and browser racing games.

---

## Architecture

```mermaid
flowchart LR
    Cam["Webcam Frame (OpenCV)"] --> Tracker["VisionTracker (MediaPipe HandLandmarker)"]
    Tracker -->|"2-Hand Wrist Angle + Grip Openness"| Calib["CalibrationSession (3s Neutral Pose -> config.json)"]
    Tracker -->|"Raw Steering / Throttle / Brake"| Filter["OneEuroFilter (min_cutoff, beta)"]
    Calib --> Filter
    Filter -->|"Smoothed [-1,1] & [0,1]"| Factory["driver_factory.create_driver()"]
    Filter --> HUD["TelemetryHUD (Skeletons, Wheel, FPS, Latency)"]
    Factory -->|Linux| Linux["LinuxDriver (vgamepad / uinput)"]
    Factory -->|Windows| Win["WindowsDriver (vgamepad / ViGEmBus)"]
    Factory -->|macOS| Mac["MacOSDriver (pynput PWM + WebSocket)"]
    Linux -.->|"udev PermissionError fallback"| WS["WebSocketDriver (ws://localhost:8765 @ 60Hz)"]
    Win -.->|"Missing ViGEmBus fallback"| WS
    Mac --> WS
    Filter -->|"Optional --log-benchmark"| Bench["benchmarks/plot_filter.py (CSV + Matplotlib)"]
```

### Key Features
- **Dual-Hand Virtual Steering**: Tracks left and right wrist landmarks (`WRIST = 0`) via MediaPipe `HandLandmarker` (`num_hands=2`), computing scale- and distance-invariant inter-wrist tilt (`atan2(dy, dx)`).
- **Proportional Grip Throttle & Brake (`GAS` / `COAST` / `BRAKE`)**: Computes a scale-invariant `grip_ratio` (`[0.0, 1.0]`) from wrist (`0`) to fingertips (`8, 12, 16, 20`) normalized by palm size (`||P_0 - P_9||`), averaged across both hands — squeezing closed (`<= 0.35`) accelerates, relaxing (`0.35–0.55`) coasts cleanly, and opening fingers (`>= 0.55`) brakes proportionally, with a 10-frame hands-off safety decay failsafe.
- **One-Euro Adaptive Filtering**: Eliminates webcam landmark jitter while holding a straight line (`min_cutoff = 1.0 Hz`) while scaling cutoff dynamically during rapid cornering (`beta = 1.5`) for ~1-frame lag.
- **3-Second Startup Calibration**: Captures your natural relaxed wheel posture over 3.0 seconds and persists `neutral_angle_deg`, `max_steer_angle_deg`, `deadzone`, and filter gains to `config.json`.
- **Cross-Platform Driver Abstraction**:
  - **Linux**: Native Xbox 360 gamepad (`VX360Gamepad` via `/dev/uinput`) with automatic `udev` fix instructions & `WebSocketDriver` fallback.
  - **Windows**: Native Xbox 360 gamepad (`VX360Gamepad` via `ViGEmBus`) with `WebSocketDriver` fallback.
  - **macOS**: `pynput` 25Hz Pulse-Width Modulation (PWM) analog key tapping + simultaneous `WebSocketDriver`.
  - **Browser Games (Any OS)**: Built-in 60Hz JSON WebSocket server on `ws://localhost:8765`.

---

## Installation & OS Setup

### 1. Clone & Create Virtual Environment (Python 3.10–3.12)
```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
> **Note**: On first run, `VisionTracker` automatically downloads Google's `hand_landmarker.task` bundle to `models/hand_landmarker.task` if not already present.

### 2. Platform-Specific Controller Setup

#### Fedora / Linux (`uinput`)
Linux uses the kernel `uinput` subsystem via `vgamepad`. To grant your user non-root access to `/dev/uinput`:
```bash
sudo modprobe uinput
echo 'KERNEL=="uinput", MODE="0660", GROUP="input", TAG+="uaccess", OPTIONS+="static_node=uinput"' | sudo tee /etc/udev/rules.d/99-uinput.rules
sudo usermod -aG input "$USER"
sudo udevadm control --reload-rules && sudo udevadm trigger
```
Log out and log back in (or reboot) if you just added yourself to the `input` group. If `/dev/uinput` is unavailable or lacks permissions, `LinuxDriver` prints these exact instructions and falls back to `WebSocketDriver`.

#### Windows (`ViGEmBus`)
1. Download and install the signed **ViGEmBus** driver from [nefarius/ViGEmBus releases](https://github.com/nefarius/ViGEmBus/releases).
2. Reboot if prompted, then launch SteerCV — racing games will detect a standard Xbox 360 controller automatically.

#### macOS (`pynput` PWM + WebSocket)
1. Install dependencies inside `.venv` (which includes `pynput` on `Darwin`).
2. Grant **Accessibility** permission to your terminal/IDE under **System Settings → Privacy & Security → Accessibility** so `pynput` can send PWM steering/throttle/brake key events (`a`/`d`/`w`/`s`).
3. For full analog steering in browser games on macOS, connect directly to the concurrent WebSocket server at `ws://localhost:8765`.

---

## Usage

### Run SteerCV
```bash
# Auto-detect OS driver and run 3-second calibration on first launch
python main.py

# Force 3-second recalibration
python main.py --recalibrate

# Emit PWM Arrow-key presses for keyboard-only browser games (e.g. CrazyGames / Racing Limits)
python main.py --keyboard
python main.py --keyboard --key-scheme wasd

# Stream directly to browser games via WebSocket only (ws://localhost:8765)
python main.py --websocket-only

# Record live steering filter telemetry to benchmarks/filter_telemetry.csv
python main.py --log-benchmark
```

### Interactive Controls
- **`R`**: Trigger a fresh 3-second neutral-pose calibration.
- **`Q`** or **`Esc`**: Reset controller outputs to neutral and quit cleanly.

### Browser Game Integration (`ws://localhost:8765`)
Connect from any browser racing game or Tampermonkey/userscript to receive 60Hz JSON frames (`{"steering": -1..1, "throttle": 0..1, "brake": 0..1}`):
```js
const ws = new WebSocket("ws://localhost:8765");
ws.onmessage = (event) => {
  const { steering, throttle, brake } = JSON.parse(event.data);
  // Apply to your game's steering wheel, throttle, and brake axes
};
```

---

## Benchmarks & One-Euro Filter Analysis

Generate the filter telemetry CSV (`benchmarks/filter_telemetry.csv`) and comparison chart (`benchmarks/filter_comparison.png`):
```bash
python -m benchmarks.plot_filter
```
Or plot a recorded live driving session:
```bash
python -m benchmarks.plot_filter --csv-in benchmarks/filter_telemetry.csv
```

![One-Euro Filter Comparison](benchmarks/filter_comparison.png)

| Metric | Raw Webcam Signal | One-Euro Filtered (`min_cutoff=1.0, beta=1.5`) | Improvement |
| :--- | :--- | :--- | :--- |
| **Idle RMS Jitter** | `0.0214` | `0.0043` | **79.9% reduction** |
| **Estimated Turn Lag** | — | `16.7 ms` (~1 frame @ 60Hz) | Near-zero lag |
| **End-to-End Frame Latency** | *\<placeholder: run live webcam session\>* | *\<placeholder: run live webcam session\>* | Target `< 20 ms` |

---

## Running Tests
```bash
pytest -v tests/
```
`tests/test_drivers.py` uses `unittest.mock` to verify OS backend selection (`Linux`, `Windows`, `Darwin`), `udev` fallback behavior, clamping, macOS PWM modulation, 60Hz WebSocket JSON streaming, and live `LinuxDriver` initialization against `/dev/uinput`.

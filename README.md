# Witness VFX

**Live 10-Panel 3D Fusion Viewer:** https://witness-vfx-demo.netlify.app

Witness VFX is a three-part multi-sensor camera rig and VFX pipeline built for an iPhone 16 Pro Max mounted alongside a cinema A-Cam, paired with an offline Blender Cycles relighting pipeline on Apple Silicon and a browser-based 10-panel 3D fusion dashboard.

## Architecture

1. **`ios/WitnessCapture/` (iPhone 16 Pro Max Capture App)**
   - SwiftUI + ARKit / AVFoundation Multi-Cam app that records synchronized `.witness` take bundles matching `schema/witness-take.v1.json`.
   - Captures Front RGB + TrueDepth depth/face mesh, Rear RGB + LiDAR depth, 100 Hz 6-DOF pose and IMU (`pose_imu.jsonl`), 48 kHz 24-bit spatial audio (`audio_4ch.wav`), and printable ArUco calibration boards.
   - Includes both **ARKit World-Tracking mode** (full 6-DOF world pose + rear LiDAR + tracked face mesh) and **Multi-Cam mode** (synchronized front video + TrueDepth depth + rear video).
2. **`pipeline/` (Offline Blender Cycles + Matting + Relighting CLI)**
   - Python + Blender 5.2.1 LTS CLI (`pipeline/witness_cli.py`) that processes `.witness` takes end to end:
     - `generate-sample`: synthesizes a calibrated 48-frame `.witness` take (`sample-take/C0066.witness`).
     - `calibrate`: solves the rigid iPhone-to-A-Cam offset via ArUco markers and sample-accurate audio sync.
     - `render-bg`: renders parallax-matched Blender Cycles backgrounds (`workshop`, `canyon`, `nebula`) and spherical light probes at the subject position.
     - `roto`: pulls green-screen-free alpha mattes.
     - `relight-composite`: divides out original room lighting, applies TrueDepth normal-guided relighting from each scene's Cycles light probe, composites the final plates, and writes `viewer_pack/viewer_pack.json` + 512x288 frames.
3. **`viewer/` (10-Panel 3D Fusion Web Viewer)**
   - Vite + TypeScript + Three.js dashboard displaying Front RGB, TrueDepth thermal + normal map, Rear RGB, Rear LiDAR depth + G-meter, 3D Fusion 6-DOF mesh + 12,086-point room/face cloud, A-Cam Final with Relighting Compare split-screen, live IMU waveforms, 3D iPhone attitude wireframe, 4-channel spatial audio radar, and Capture metadata.
   - Ships preloaded with the real Blender Cycles + relit `C0066` sample take and supports drag-and-drop or folder picker loading for any processed `.witness` folder.

## Quick Start

### 1. Build & Install `WitnessCapture` on iPhone 16 Pro Max (Xcode)

```bash
open ios/WitnessCapture/WitnessCapture.xcodeproj
```

1. Select the **WitnessCapture** target -> **Signing & Capabilities** -> pick your Apple Developer Team.
2. Connect your iPhone 16 Pro Max, select it as the run destination, and press **Run** (`Cmd+R`).
3. Verify headless compilation from the terminal at any time:
   ```bash
   cd ios/WitnessCapture
   xcodebuild -project WitnessCapture.xcodeproj -scheme WitnessCapture \
     -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build
   ```
4. Record a take in **Multi-Cam** mode (for front RGB + TrueDepth depth) or **ARKit** mode (for 6-DOF world tracking + rear LiDAR), then AirDrop or copy the resulting `.witness` bundle to your Mac.

### 2. Run the Offline Blender Cycles + Relighting Pipeline (M5 Pro + Blender 5.2.1 LTS)

```bash
cd pipeline
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# End-to-end sample take (or point --take at your own .witness bundle)
.venv/bin/python witness_cli.py generate-sample --out ../sample-take/C0066.witness --frames 48
.venv/bin/python witness_cli.py calibrate --take ../sample-take/C0066.witness
.venv/bin/python witness_cli.py render-bg --take ../sample-take/C0066.witness --scenes workshop,canyon,nebula --samples 24
.venv/bin/python witness_cli.py roto --take ../sample-take/C0066.witness
.venv/bin/python witness_cli.py relight-composite --take ../sample-take/C0066.witness
```

### 3. Run or Load Takes in the 10-Panel Web Viewer

- **Hosted viewer:** open https://witness-vfx-demo.netlify.app and click **Load .witness Take** (or drag and drop a `.witness` folder containing `viewer_pack/viewer_pack.json` onto the page).
- **Local dev server:**
  ```bash
  cd viewer
  npm install
  npm run dev
  ```


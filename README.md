# Nano Banana 3 — Visual Perception Studio

A native Rust desktop app powered by **Gemini Nano Banana 3** (`gemini-nano-banana-3`) for **Promptable Visual Perception**—built for extracting 3D/automotive PBR & geometry maps from photos using either the **Standard real-time API** or the **50%-off asynchronous Batch API**.

## Features

- **5 Configurable Perception Passes:**
  - **Surface Normal Map:** Uses Google's official calibrated camera-space 3D normal prompt (`[TASK: SURFACE_NORMAL_ESTIMATION]`, 9 RGB anchors) with glass/clearcoat first-surface steering + optional automatic **OpenGL `+X` normal conversion** (`*_normal_opengl.png`) for Blender.
  - **Metric Depth — First Surface:** Uses Google's official Hilbert rainbow metric depth prompt (`[TASK: MONOCULAR_METRIC_DEPTH]`) treating glass/windshields as opaque first surfaces, plus automatic **16-bit grayscale depth decoding** (`*_depth_first_16bit.png`) ported directly from Google's `decode_hilbert_depth`.
  - **Metric Depth — Through-Glass:** Predicts the metric depth of interiors and objects *behind* glass/windows, plus automatic **16-bit grayscale depth decoding** (`*_depth_through_16bit.png`).
  - **Flat Albedo:** Extracts pure 1:1 unlit diffuse base colors, stripping directional lighting, specular reflections, clearcoat glare, and shadows.
  - **Object Mask + Isolated Cutout:** Uses Google's official `[TASK: REFERRING_SEGMENTATION]` prompt with customizable target object text (defaults to `"the car"` with quick automotive presets) + optional binary mask (`*_mask_bin.png`) and transparent RGBA cutout (`*_cutout.png`).
- **Both Standard & Batch API Modes:**
  - **Send Now (Standard API):** Calls Google's official `v1beta/interactions` endpoint with lossless `image/png`, `1K`–`8K` resolution, and `thinking_level: high` for instant single-photo or queue processing.
  - **Submit Batch (50% Off):** Uploads each source photo once via Gemini Files API, submits an asynchronous `batchGenerateContent` job, and saves the Job ID + photo mapping to `local_data/batch_jobs.json`. **Safe to close the app or shut down your PC**—reopen anytime within 6 weeks, click **Refresh Status**, and click **Download & Extract Maps**.
- **Side-by-Side Map Previewer:** Drag & drop single photos or whole folders, see live Standard vs Batch cost estimates before sending, and inspect every generated map side-by-side against the original photo.
- **Project-Local Storage Only:** All config (`local_data/config.json`), saved batch jobs (`local_data/batch_jobs.json`), and temporary batch manifests stay strictly inside `local_data/` (never writes to `C:\`).

## Build & Run

```powershell
# Run unit tests (verifies Hilbert depth decoder & OpenGL normal math)
cargo test

# Build optimized Windows release binary
cargo build --release

# Launch app
.\target\release\nano-banana-perception.exe
```

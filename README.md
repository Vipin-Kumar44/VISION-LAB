# VisionLab

An interactive Computer Vision learning and experimentation platform. Pick an algorithm, bring an image, change parameters and *see* every stage, number and pixel-level calculation - all computed from **your** image by the backend.

> Status: **120 of 167 catalogued algorithms are implemented** (Gaussian Blur as the polished reference, 119 more on a shared engine), plus an Experiment Lab with a pipeline builder. The other 47 (pretrained deep-learning models, video, stereo/3-D, transformers) are listed and clearly marked *planned*. Nothing marked "implemented" is faked; places that use a simulated second view, random untrained weights or a wrapped OpenCV routine say so in the app. See [docs/algorithms.md](docs/algorithms.md) and [docs/progress.md](docs/progress.md).

## Quick start (Windows - Git Bash)

```bash
cd /d/Project/VisionLab
/usr/bin/bash scripts/setup.sh        # once: Python 3.11 env (via uv) + npm packages
```

Then two terminals:

```bash
/usr/bin/bash scripts/run_backend.sh   # API  -> http://127.0.0.1:8000  (docs at /docs)
/usr/bin/bash scripts/run_frontend.sh  # Web  -> http://localhost:5173
```

Open <http://localhost:5173>. Re-run `scripts/setup.sh` after pulling changes that touch `package.json` or `requirements.txt` (it is safe to repeat).

> Use `/usr/bin/bash`, not plain `bash`: on some Windows machines `bash` resolves to the WSL launcher.

Run all tests: `/usr/bin/bash scripts/test.sh`

## Requirements

| Part | Version | Notes |
|---|---|---|
| Python | **3.11** | installed by `uv` automatically (no admin rights) |
| Node.js | 20+ (LTS) | `node --version` |
| Backend libs | see `backend/requirements.txt` | pinned; NumPy/SciPy are held at the newest releases that support 3.11 |
| Frontend libs | see `frontend/package.json` + lockfile | React 19, Vite, Tailwind 4, Zustand, Recharts, KaTeX |

PyTorch/Torchvision are installed and verified to import, but no algorithm uses them yet (they are for the planned pretrained-model algorithms). CNN-basics demos are plain NumPy/SciPy.

## What you can do today

* **Explore** the 167-entry library (search, category and status filters). Backend-driven: the UI reads the algorithm registry.
* **Gaussian Blur workspace** (reference implementation): kernel size, σx, σy, border mode · synchronized zoom/pan, side-by-side or wipe comparison, difference image · change analysis · 8 real processing stages · equations, kernel matrix / heatmap / 3-D surface · pixel inspector · kernel-movement animation · export · saved experiments.
* **113 further algorithm workspaces** in these groups: fundamentals (17), spatial filters (11), edges incl. Canny (7), thresholding/segmentation (10), morphology (8), enhancement/noise/restoration/quality metrics (12), geometric transforms incl. homography (9), frequency domain (11), feature detection/matching/RANSAC (8), detection building blocks (7), CNN basics (13). Each shows: parameters, original-vs-output, change analysis, **every intermediate stage** (images, matrices, tables, plots), equations with the numbers computed from your image, a **pixel inspector** (with an independent recomputation and an "equals output" check wherever the algorithm allows it), and export (images, JSON config, Markdown report).
* **Experiment Lab**: (1) **pipeline builder** - chain up to 8 algorithms, each receives exactly the previous output, automatic conversions (colour→gray, gray→binary) are reported per step, reorder/remove/edit steps, open any step in its own workspace on its real input, save pipelines in the browser; (2) **multi-algorithm comparison** - up to 4 algorithms on one image, side by side with metrics; (3) Gaussian parameter comparison.
* **Not available yet** (listed, marked planned, API returns 501): pretrained classifiers/detectors (YOLO, SSD, R-CNN, VGG, ResNet, MobileNet, ViT…), video/optical flow/tracking, stereo/3-D, advanced segmentation networks. See [docs/algorithms.md](docs/algorithms.md) for the reasons.

## Project layout

```
backend/app/
  api/          REST routes (thin: validation, limits, error mapping)
  core/         config + limits, secure image store, algorithm registry
  algorithms/   catalog.py (planned entries) and one package per implemented algorithm
  services/     processing + caching
  schemas/      request models
backend/tests/  pytest suite (414 tests incl. a smoke test for every algorithm)
frontend/src/   pages, components (image-viewer, visualizations, mathematics, algorithm-workspace), stores, services
frontend/tests/ vitest suite (24 tests)
sample_images/  bundled samples (scikit-image data, public domain / CC0)
docs/           architecture, API, algorithm notes, progress checklist
```

## Troubleshooting

* **`wsl: WSL installation appears to be corrupted`** - you ran plain `bash`. Press Ctrl+C and use `/usr/bin/bash scripts/...` inside Git Bash.
* **"Cannot reach the VisionLab backend"** in the browser - start `scripts/run_backend.sh` and keep it running.
* **Fonts or new packages missing after an update** - run `/usr/bin/bash scripts/setup.sh` again.
* **Image rejected** - PNG/JPEG/BMP/WEBP, ≤ 10 MB, ≤ 3 megapixels, ≤ 4096 px per side.
* **Port in use** - change `--port` in `scripts/run_backend.sh` and the proxy target in `frontend/vite.config.ts`.

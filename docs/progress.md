# Progress checklist

## Done
- [x] Repository inspected and architecture established; Python 3.11 environment verified (NumPy 2.4.6, SciPy 1.17.1, OpenCV-contrib 5.0.0.93, scikit-image 0.26, FastAPI 0.162, PyTorch 2.15 import)
- [x] Algorithm registry with 167 catalogued algorithms in 16 categories - **114 implemented**, 53 planned
- [x] Secure upload pipeline, limits, timeouts, caching, stale-request protection
- [x] Design system, landing page, searchable library, Learn / Experiment modes
- [x] **Gaussian Blur** reference workspace (kernel, convolution, borders, 8 stages, pixel inspector, animation, analysis, export)
- [x] **Generic algorithm engine** (`core/generic.py`): declarative `@algo` registration, automatic validation, input-conversion notices, stage storage, change analysis, per-pixel inspector - one frontend workspace renders all of them
- [x] **Step-by-step numbers view** on every algorithm page (`core/steps.py`, `algorithms/stepping.py`, `components/generic/StepView.tsx`): number grids for input and output with a Numbers/Image switch, a movable 4×4-28×28 region, a sliding window with Play / Step / Back / Run all, and the real per-position calculation (24 sliding-window algorithms incl. Gaussian, pooling and strided CNN layers; 8 point operations; the rest show numbers only). Each position is recomputed independently and checked against the output
- [x] Two-image support: a new `image` parameter type (second image chosen from samples/uploads, validated id, loaded by the service and injected as `_arr_<param>`) and 6 real stitching algorithms (SIFT/ORB detection, ratio-test matching, RANSAC homography, perspective warp, blending, panorama with crop). With no second image a labelled simulated pair with known ground truth is used (corner error vs truth is reported); unrelated or non-overlapping images produce a clear error rather than a bogus mosaic
- [x] 119 algorithms on that engine (see [algorithms.md](algorithms.md)); a bug found by cross-checking was fixed on the way (Canny's diagonal non-maximum suppression had its two diagonals swapped: agreement with OpenCV rose from 19 % to 99 %)
- [x] Experiment Lab: pipeline builder (backend `POST /api/pipeline/run`), multi-algorithm comparison, Gaussian parameter comparison, saved pipelines
- [x] Tests actually executed: **backend 414 passed, frontend 32 passed**; TypeScript compiles and the production build succeeds; every one of the 120 workspaces was opened in a real browser with all stage tabs clicked (0 console errors, 0 failed requests); 390 px mobile layout has no horizontal overflow; pixel-inspector values were compared with the served PNG for several algorithms; the Lab was exercised end to end (build, reorder, save, open step in workspace, compare)

## Known limits (honest list)
- Pretrained deep-learning models, video, stereo/3-D and transformers are **planned only** (see algorithms.md)
- Wrapped OpenCV routines (SIFT, ORB, CLAHE, k-means, watershed, FLANN, NL-means, contour tracing) are real computations but not re-derived; each lesson says so
- Inspectors give an independent recomputation (`verified`) only where the algorithm is a per-pixel formula; for global/iterative algorithms the inspector shows the patches and says "not independently re-derived"
- Feature matching and RANSAC (and stitching) use a simulated second view with a *known* transform unless you choose a second image (labelled); stitching assumes a planar scene or pure camera rotation and is not tested on real photo sets beyond crops of the sample images
- Images over 1000 px are downscaled inside SIFT/ORB/matching for speed (a notice says so)
- A timed-out request's thread finishes in the background (no hard cancellation)
- No screen-reader audit has been done; no automated browser tests in CI (browser checks were run by hand with Playwright during development)
- The step view animates only genuine sliding-window / per-pixel algorithms; opening/closing, top-hat/black-hat, Canny, bilateral for very large windows, geometry, frequency, feature and detection algorithms show numbers without an animation. Large windows (e.g. 25×25 adaptive threshold) make wide grids that scroll sideways
- Intermediate pipeline images are temporary server files (deleted after an hour)

## Next
- [ ] Use the second-image parameter for stereo vision (not built)
- [ ] Pretrained model algorithms (needs weight download and offline verification)
- [ ] Video input for background subtraction / optical flow / tracking
- [ ] Accessibility audit; Playwright tests in CI

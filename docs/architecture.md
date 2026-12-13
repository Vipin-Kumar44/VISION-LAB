# Architecture

## Principles
1. **The backend computes, the browser draws.** Output images, kernels, stage data and pixel calculations are produced in Python from the uploaded pixels. The browser never re-implements an algorithm.
2. **Metadata, implementation and teaching copy are separate.** For each algorithm: `*_content.py` (metadata + educational text), `*.py` (maths), and the generic frontend components that render them.
3. **Honest labelling.** Every stage declares its kind: `image` (a computed array), `matrix` (computed numbers), `on_demand` (computed for one selected pixel) or `conceptual`. Algorithms not implemented are `status: "planned"` and return HTTP 501.

## Backend
* `core/registry.py` - `AlgorithmMeta`, `ParamDef`, `StageDef`, `AlgorithmImpl` contract (`validate`, `run`, `inspect`, `region`) and the global `registry`.
* `algorithms/catalog.py` registers all planned algorithms from the specification (16 categories). Implemented modules call `registry.register(...)`, replacing the planned entry with the same id.
* `core/image_store.py` - secure intake: magic-byte check, header-first dimension limits, re-encoding to PNG, random ids, regex-validated ids (no paths), retention cleanup.
* `services/processing.py` - runs an algorithm, writes result PNGs, caches by SHA-256 of `(algorithm, image id, *normalised* params)`.
* `api/routes.py` - REST. Blocking work runs in a thread under a 30 s timeout.

### Generic algorithm engine (`core/generic.py`)
Most algorithms are declared in 20-60 lines with the `@algo` decorator: parameters (`P.int/num/sel/bool`), teaching copy (`what`, `how`, `equations`, `applications`, `limitation`), an input requirement (`requires="any|gray|binary|color"`) and a function `fn(img, p) -> Result(output, stages, values, notes)`. The engine then provides:
* parameter validation and normalisation (stable cache key), 400/422 error mapping;
* **explicit input conversion notices** (colour→gray, gray→binary, gray→colour) - never silent;
* storage of every stage image (`stage_<id>.png`), plus matrix/table/plot/conceptual stages. Each stage is labelled `computed` or `illustration`;
* change analysis (statistics, histograms, and - only when meaningful, `compare=True` and same size - MAD/RMSE/PSNR/SSIM/difference image);
* an `image` parameter type (`P.image`) for algorithms that need a second picture. The API accepts only a sample id or a 32-hex upload id (anything else is a 422); `ProcessingService._with_arrays` loads it and injects the pixels as `_arr_<param id>`, and `''` means "use the labelled simulated view". The cache key includes the chosen image id.
* a step-by-step view (`core/steps.py`): `POST /algorithms/{id}/steps` returns, for a region of up to 28×28 output cells, the input numbers (with cells outside the image filled by the algorithm's border rule), the real output numbers and, per position, the window origin, the calculation text/tables and a `verified` flag. It reuses each algorithm's independent per-pixel recomputation (the pixel-inspector function) or a dedicated hook in `algorithms/stepping.py` for strided/scaled cases (pooling, stride, convolution, adaptive threshold, morphological gradient); `step_mode` in the catalogue is `window`, `pixel` or `static`.
* a generic pixel inspector (input/output 7×7 patches) and an optional per-algorithm `inspect` function that returns lines/tables and a `verified` flag from an *independent* recomputation;
* `simulated=` text for algorithms that need a degraded copy or second view (shown in the UI and in reports).

### Adding an algorithm
1. Pick or create a module in `app/algorithms/` (modules are imported by `algorithms/__init__.py::load_all`).
2. Write `@algo("existing_catalog_id", params=[...], what=..., how=[...], equations=[(title, tex)], ...)` above a function returning `Result(...)`. The id must be in `catalog.py`, or give `name=` and `category=` to create a new entry.
3. If the algorithm is a per-pixel formula, add an `inspect=` function that recomputes the pixel independently and returns `{"lines": [...], "verified": bool}`.
4. Compare against an independent reference (OpenCV / SciPy / scikit-image / closed form) and expose the difference in `Result.values`; add an assertion to `tests/test_algorithms.py`. The parametrised smoke test already checks every algorithm for: RGB and gray input, determinism, uint8 outputs, stage images present, inspector never reporting `verified=False`.
5. The frontend needs no change: parameter controls, stages, plots, inspector and export are driven by the response.
Gaussian Blur keeps its own richer contract (`algorithms/filtering/gaussian_blur.py`).

### Pipelines (`services/pipeline.py`)
`POST /api/pipeline/run` executes up to 8 steps. Each step is a normal `ProcessingService.process` call (same validation/cache), its output is stored as a temporary image and becomes the next step's input, so a step can be re-opened in its workspace with identical numbers.

## Frontend
* `pages/WorkspaceEntry.tsx` picks the Gaussian reference workspace or `pages/GenericWorkspace.tsx` (store `stores/generic.ts`, components in `components/generic/`).
* Zustand store `stores/workspace.ts`: current algorithm, image, params, result, selection. Each request aborts the previous one and a sequence number discards stale responses; parameter edits are debounced (220 ms).
* `ParameterPanel` is schema-driven from `ParamDef`.
* Visualization components are reusable: `ZoomPair` (synchronised zoom/pan, pixel selection by click or keys), `MatrixGrid`, `KernelView` (matrix/heatmap/3-D), `HistogramChart`, `StageExplorer`, `PixelInspector`, `KernelAnimation`, `Equation` (KaTeX).
* Learn mode folds heavy numeric sections behind disclosures; Experiment mode shows everything. Same data, same API calls.

## Design system
Tokens live in `src/styles/index.css` (`@theme`): ivory `#F7F3EA`, paper `#FFFCF5`, charcoal `#292B28`, burnt orange `#C96B42` (fills, markers, focus), terracotta `#A94F35` (primary buttons and small accent text - 5.4:1 contrast), sage `#87947A`, olive `#B0A77F`, warm grey `#DCD6CB`. Fraunces (headings), Inter (UI), IBM Plex Mono (numbers, equations). Scientific plots use their own scales: a sequential warm ramp for kernel weights (true lightness ramp), grayscale for pixel data.

## Performance and limits
10 MB upload, 3 MP, 4096 px/side, kernel ≤ 31, region ≤ 8×8, 30 s request timeout, 1 h temp-file retention. A 2.9 MP RGB image processes in about 4 s (convolution ≈ 1.3 s; the rest is SSIM, histograms and PNG encoding).

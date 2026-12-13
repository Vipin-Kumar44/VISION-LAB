# API (FastAPI - interactive docs at `http://127.0.0.1:8000/docs`)

| Method & path | Purpose |
|---|---|
| `GET /api/health` | status, implemented/total algorithm counts |
| `GET /api/categories` | 16 categories with counts |
| `GET /api/algorithms?category=&q=&status=` | registry listing (metadata, params, stages) |
| `GET /api/algorithms/{id}` | one algorithm incl. educational `content` |
| `GET /api/samples` | bundled sample images |
| `POST /api/images` (multipart `file`) | upload; returns image record and id |
| `GET /api/images/{id}.png`, `GET /api/images/{id}/info` | normalised 8-bit image / metadata |
| `POST /api/algorithms/{id}/process` `{image_id, params}` | run; returns kernel, stages, mathematical data, change analysis, metrics and image URLs |
| `POST /api/algorithms/{id}/inspect` `{image_id, params, x, y}` | per-pixel calculation (neighbourhood, products, sum, rounding, check) |
| `POST /api/algorithms/{id}/region` `{image_id, params, x0, y0, width, height}` | patch + sums + outputs for the kernel animation (≤ 8×8) |
| `POST /api/pipeline/run` `{image_id, steps:[{algorithm, params}]}` (1-8 steps) | chain algorithms; returns per step: output image id/URL, `result_id`, sizes, conversion notices, key values, mean change |
| `GET /api/results/{result_id}/{name}.png` | computed images (`output`, `difference`, `padded`, `stage_<id>`) |

Status codes: `400` rejected/unreadable image, `404` unknown id or expired, `413` too large, `422` invalid parameter, `501` algorithm planned, `504` timeout.

Images are returned as URLs, never as embedded arrays. Coordinates: `x` = column, `y` = row, origin top-left.

## Result shape of generic-engine algorithms
`process` returns `layout: "generic"`, `notices[]` (automatic conversions), `stages[]` (`kind` = image/matrix/table/plot/conceptual, `label` = computed/illustration, `image` key into `images`, `data`, `numbers`), `mathematical_data` (`equations[{title,tex}]`, `values`, `locality`, `simulated`), `change_analysis` (`difference` is `null` when pairwise metrics are not meaningful), `images{input, output, difference?, stage_*}`.
`inspect` returns the input/output 7×7 patches, `lines`, `tables` and `verified` (`true`/`false`, or `null` = not independently re-derived). If the output has a different size from the input there is no one-to-one output pixel and `same_size` is `false`.


## Parameter types
`integer`, `number`, `select`, `boolean` and `image`. An `image` parameter holds the id of a sample or uploaded image (`POST /api/images`), or `''` for the simulated default; an invalid id returns `422`.


## Step-by-step region
`POST /api/algorithms/{id}/steps` with `{image_id, params, x0, y0, width, height}` (output coordinates, 1-28 cells per side) returns `mode` (`window`/`pixel`/`static`), `window {kh, kw}`, `input {x0, y0, values, outside, known, border}`, `output`, and `steps[]` (`x, y, wx, wy, lines, tables, verified`). A region outside the output or larger than 28×28 (or too large to send for a big window) is a `422`.

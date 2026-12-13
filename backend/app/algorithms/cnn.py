"""Category K - neural-network building blocks on a single image.

Everything here is computed for real from the uploaded image, but NO network is pretrained:
filters are fixed and hand-designed, random layers use a fixed seed and are labelled "untrained", and the two
learning demos (perceptron, backpropagation) really train on pixels sampled from your image."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage
from scipy.special import expit, softmax as sp_softmax
from skimage.measure import block_reduce

from ..core.generic import P, Result, algo, image_stage, matrix_stage, norm_u8, plot_stage, rgb_u8, table_stage, u8, gray_u8

C = dict(category="cnn_basics")
FILTERS = {
    "sobel_x": ("Sobel X (vertical edges)", [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]), "sobel_y": ("Sobel Y (horizontal edges)", [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]),
    "blur": ("Box blur", [[1 / 9] * 3] * 3), "sharpen": ("Sharpen", [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]), "laplacian": ("Laplacian (blobs/edges)", [[0, 1, 0], [1, -4, 1], [0, 1, 0]]),
    "emboss": ("Emboss", [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]]), "outline": ("Outline", [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])}
FILTER_PARAM = P.sel("filter", "Filter (fixed, hand-designed)", "sobel_x", [(k, v[0]) for k, v in FILTERS.items()], "A fixed 3×3 filter. A trained CNN would learn such weights; here they are chosen by hand.")
NOTRAIN = "Filters/weights here are FIXED or RANDOM (seeded), not trained. This shows the mechanics of the layer, not a learned model."
G01 = lambda img: img.astype(np.float64) / 255.0


def xcorr_valid(a, K, stride=1):
    """Explicit sliding-window cross-correlation (what CNN libraries call convolution)."""
    from numpy.lib.stride_tricks import sliding_window_view
    k = K.shape[0]; win = sliding_window_view(a, (k, k))[::stride, ::stride]
    return np.einsum("ijkl,kl->ij", win, K)


def pad(a, p, mode):
    return np.pad(a, p, mode={"zero": "constant", "reflect": "reflect", "replicate": "edge"}[mode])


def act(name, x):
    if name == "relu": return np.maximum(x, 0)
    if name == "leaky": return np.where(x > 0, x, 0.1 * x)
    if name == "sigmoid": return expit(x)
    if name == "tanh": return np.tanh(x)
    if name == "softplus": return np.logaddexp(0, x)
    return 0.5 * x * (1 + np.vectorize(math.erf)(x / math.sqrt(2))) if x.size < 5000 else 0.5 * x * (1 + __import__("scipy.special", fromlist=["erf"]).erf(x / math.sqrt(2)))


def bars_image(vals, labels, title="", w=640, h=300):
    im = np.full((h, w, 3), 252, np.uint8); n = len(vals); mx = max(max(vals), 1e-9); bw = (w - 60) / n
    for i, v in enumerate(vals):
        x0 = int(40 + i * bw + 4); x1 = int(40 + (i + 1) * bw - 4); y1 = h - 40; y0 = int(y1 - (h - 80) * v / mx)
        cv2.rectangle(im, (x0, y0), (x1, y1), (201, 107, 66), -1); cv2.putText(im, f"{v:.3f}", (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (41, 43, 40), 1, cv2.LINE_AA)
        cv2.putText(im, str(labels[i]), (x0, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (41, 43, 40), 1, cv2.LINE_AA)
    cv2.line(im, (36, h - 40), (w - 10, h - 40), (110, 110, 110), 1); cv2.putText(im, title, (40, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (41, 43, 40), 1, cv2.LINE_AA)
    return im


@algo("convolution", requires="gray", compare=False, locality="Local: each output value uses a k×k window.", **C,
      params=[FILTER_PARAM, P.sel("mode", "Output size", "valid", [("valid", "Valid (shrinks)"), ("same", "Same (zero-padded)")], "Whether the border is padded."), P.num("bias", "Bias b", 0.0, -1.0, 1.0, "Added to every output value (image scaled 0-1).", 0.05)],
      what="A convolutional layer slides a small filter over the image and, at every position, multiplies it element-wise with the pixels underneath and adds them up. The resulting map shows where the filter's pattern is present. (CNN libraries compute cross-correlation and call it convolution.)",
      how=["Place the k×k filter on a window of the image.", "Multiply element by element and sum, then add the bias.", "Move one pixel and repeat.", "Valid mode drops positions where the filter would hang over the edge."],
      equations=[("Layer output", r"y(i,j)=b+\sum_{u,v}K(u,v)\,x(i+u,\,j+v)"), ("Output size (valid)", r"H_{out}=H-k+1")], applications=["Feature extraction", "First layer of every CNN"], limitation=NOTRAIN,
      inspect=lambda src, p, x, y, out: _conv_inspect(src, p, x, y, out))
def conv(img, p):
    K = np.array(FILTERS[p["filter"]][1], float); a = G01(img)
    if p["mode"] == "same": a = pad(a, 1, "zero")
    y = xcorr_valid(a, K) + p["bias"]; ref = cv2.filter2D(G01(img).astype(np.float32), -1, K.astype(np.float32), borderType=cv2.BORDER_CONSTANT).astype(np.float64) if p["mode"] == "same" else None
    out, lo, hi = norm_u8(y)
    chk = float(np.abs(y - (ref + p["bias"])).max()) if ref is not None else float(np.abs(y - (ndimage.correlate(G01(img), K, mode="constant")[1:-1, 1:-1] + p["bias"])).max())
    return Result(out, [matrix_stage("K", "Filter", K, "Fixed weights.", None, ".3f"), image_stage("result", "Feature map (min-max scaled)", out, f"Raw range {lo:.3f} to {hi:.3f}; mid-gray ≈ {(0 - lo) / (hi - lo + 1e-12) * 100:.0f}% marks 0.")],
                  {"output_shape": [y.shape[1], y.shape[0]], "raw_min": lo, "raw_max": hi, "max_abs_diff_vs_scipy_or_opencv": chk}, [NOTRAIN])


def _conv_inspect(src, p, x, y, out):
    K = np.array(FILTERS[p["filter"]][1], float); a = G01(src); h, w = a.shape
    if p["mode"] == "valid":
        if not (1 <= x < w - 1 and 1 <= y < h - 1): return {"lines": ["Valid mode has no output at the border."]}
        win = a[y - 1:y + 2, x - 1:x + 2]; ox, oy = x - 1, y - 1
    else:
        win = pad(a, 1, "zero")[y:y + 3, x:x + 3]; ox, oy = x, y
    s = float((K * win).sum() + p["bias"])
    return {"lines": [f"y = b + Σ K·x = {s:.6f}"], "tables": [{"title": "Window x (0-1)", "matrix": win.tolist(), "fmt": ".3f"}, {"title": "Filter K", "matrix": K.tolist(), "fmt": ".3f"}, {"title": "K·x", "matrix": (K * win).tolist(), "fmt": ".3f", "colorize": True}], "verified": None}


@algo("stride", requires="gray", compare=False, locality="Local windows, spaced `stride` apart.", **C,
      params=[FILTER_PARAM, P.int("stride", "Stride s", 2, 1, 8, "Pixels the filter moves between positions.")],
      what="Stride is how many pixels the filter jumps between positions. Larger strides compute fewer outputs - the feature map shrinks by about that factor - which makes a network cheaper and lets later layers see a wider area.",
      how=["Slide the filter, moving s pixels each time.", "Output size = ⌊(n − k)/s⌋ + 1 per dimension.", "The result equals the stride-1 map sampled every s-th position."], equations=[("Output size", r"n_{out}=\Big\lfloor\frac{n-k}{s}\Big\rfloor+1")], applications=["Downsampling inside CNNs"], limitation=NOTRAIN)
def stride(img, p):
    K = np.array(FILTERS[p["filter"]][1], float); a = G01(img); s = p["stride"]
    y1 = xcorr_valid(a, K); ys = xcorr_valid(a, K, s)
    n = (a.shape[0] - 3) // s + 1; m = (a.shape[1] - 3) // s + 1
    out = norm_u8(ys)[0]; up = np.kron(norm_u8(ys)[0], np.ones((s, s), np.uint8))
    return Result(out, [image_stage("full", "Stride 1 feature map", norm_u8(y1)[0], f"{y1.shape[1]}×{y1.shape[0]} positions."), image_stage("result", f"Stride {s} feature map", out, f"{ys.shape[1]}×{ys.shape[0]} positions."), image_stage("up", "Stride-s map enlarged ×s for comparison", up, "Same content, fewer samples.")],
                  {"output_shape": [ys.shape[1], ys.shape[0]], "formula_shape": [m, n], "shape_matches_formula": bool(ys.shape == (n, m)), "equals_subsampled_stride1": bool(np.allclose(ys, y1[::s, ::s]))}, [NOTRAIN])


@algo("padding", requires="gray", compare=False, locality="Local; padding supplies pixels outside the image.", **C,
      params=[FILTER_PARAM, P.int("pad", "Padding p", 1, 0, 8, "Pixels added on every side."), P.sel("mode", "Padding values", "zero", [("zero", "Zeros"), ("reflect", "Reflect"), ("replicate", "Replicate")], "What the added pixels contain.")],
      what="Without padding, a convolution shrinks the image and the border pixels are used less than central ones. Padding adds a frame of extra pixels so the output can keep the input size ('same') and borders are treated fairly.",
      how=["Add p pixels on each side (zeros, mirrored or repeated edge values).", "Run the valid convolution on the padded image.", "Output size = n + 2p − k + 1."], equations=[("Output size", r"n_{out}=n+2p-k+1"), ("'Same' for odd k, stride 1", r"p=\frac{k-1}{2}")], applications=["Keeping feature-map size", "Border handling"], limitation=NOTRAIN)
def padding(img, p):
    K = np.array(FILTERS[p["filter"]][1], float); a = G01(img); ap = pad(a, p["pad"], p["mode"]) if p["pad"] else a; y = xcorr_valid(ap, K)
    vis = norm_u8(ap)[0] if p["pad"] else u8(a * 255)
    return Result(norm_u8(y)[0], [image_stage("padded", "Padded input", vis, f"{ap.shape[1]}×{ap.shape[0]} after adding {p['pad']} px of {p['mode']}."), image_stage("result", "Feature map", norm_u8(y)[0], f"{y.shape[1]}×{y.shape[0]}")],
                  {"input_shape": [a.shape[1], a.shape[0]], "output_shape": [y.shape[1], y.shape[0]], "formula_shape": [a.shape[1] + 2 * p["pad"] - 2, a.shape[0] + 2 * p["pad"] - 2], "same_size_as_input": bool(y.shape == a.shape)}, [NOTRAIN])


def gabor_bank(n=8, size=15, sigma=3.0, lam=7.0):
    out = []
    for i in range(n):
        th = i * math.pi / n; yy, xx = np.mgrid[-(size // 2):size // 2 + 1, -(size // 2):size // 2 + 1].astype(float)
        xr, yr = xx * math.cos(th) + yy * math.sin(th), -xx * math.sin(th) + yy * math.cos(th)
        g = np.exp(-(xr ** 2 + 0.25 * yr ** 2) / (2 * sigma ** 2)) * np.cos(2 * math.pi * xr / lam); out.append(g - g.mean())
    return out


@algo("feature_maps", requires="gray", compare=False, locality="Local: 15×15 windows.", **C,
      params=[P.int("n", "Number of filters", 8, 2, 8, "Orientations of the Gabor filters (π/n apart)."), P.bool("relu", "Apply ReLU", True, "Keep positive responses only.")],
      what="Each filter in a convolutional layer produces its own feature map showing where its pattern occurs. A layer with 8 filters turns one image into 8 maps. Here the filters are oriented Gabor edge detectors, fixed by hand - the kind of pattern first-layer CNN filters often learn.",
      how=["Create a bank of oriented Gabor filters.", "Convolve the image with each.", "Optionally apply ReLU.", "Each map responds to edges of one orientation."], equations=[("Gabor", r"g(x,y)=e^{-\frac{x_\theta^2+\gamma^2y_\theta^2}{2\sigma^2}}\cos\!\big(2\pi x_\theta/\lambda\big)"), ("Map k", r"F_k=\operatorname{ReLU}(K_k\star x)")], applications=["Understanding first-layer filters", "Texture analysis"], limitation=NOTRAIN)
def fmaps(img, p):
    a = G01(img); bank = gabor_bank(p["n"]); maps = [ndimage.correlate(a, k, mode="reflect") for k in bank]
    if p["relu"]: maps = [np.maximum(m, 0) for m in maps]
    mx = max(m.max() for m in maps) + 1e-12; tiles = [u8(m / mx * 255) for m in maps]
    fl = [norm_u8(k)[0] for k in bank]; fl = [cv2.resize(f, (60, 60), interpolation=cv2.INTER_NEAREST) for f in fl]
    h, w = a.shape; cols = 4 if p["n"] > 3 else p["n"]; rows = -(-p["n"] // cols); sh, sw = h // 2, w // 2
    mont = np.full((rows * (sh + 4), cols * (sw + 4)), 247, np.uint8)
    for i, t in enumerate(tiles): r, c = divmod(i, cols); mont[r * (sh + 4):r * (sh + 4) + sh, c * (sw + 4):c * (sw + 4) + sw] = cv2.resize(t, (sw, sh), interpolation=cv2.INTER_AREA)
    kf = np.hstack(fl)
    return Result(mont, [image_stage("filters", "Filter bank", kf, "Gabor filters at different orientations (gray = 0)."), image_stage("result", "Feature maps (shared brightness scale)", mont, "Each tile responds to edges of one orientation.")],
                  {"filters": p["n"], "strongest_response": float(mx), "mean_response_per_map": [float(m.mean()) for m in maps]}, [NOTRAIN])


@algo("activation_functions", requires="gray", compare=False, locality="Per-value (applied after the convolution).", **C,
      params=[P.sel("fn", "Activation", "relu", [("relu", "ReLU"), ("leaky", "Leaky ReLU (0.1)"), ("sigmoid", "Sigmoid"), ("tanh", "tanh"), ("softplus", "Softplus"), ("gelu", "GELU")], "Non-linearity applied to the conv response."), P.num("gain", "Input gain", 4.0, 0.5, 20.0, "Multiplies the Sobel response before the activation.", 0.5)],
      what="Without a non-linear activation, stacked convolutions collapse into one linear filter. An activation function bends the response so a network can represent curved decisions. Here it is applied to the Sobel-X response of your image.",
      how=["Compute the Sobel-X response z.", "Scale by the gain.", "Apply f(z) to every value."], equations=[("ReLU", r"f(z)=\max(0,z)"), ("Sigmoid", r"f(z)=\frac1{1+e^{-z}}"), ("GELU", r"f(z)=z\,\Phi(z)")], applications=["Every neural-network layer"], limitation=NOTRAIN)
def activation(img, p):
    z = ndimage.correlate(G01(img), np.array(FILTERS["sobel_x"][1], float), mode="reflect") * p["gain"]; y = act(p["fn"], z); t = np.linspace(-6, 6, 241); f = act(p["fn"], t); d = np.gradient(f, t)
    return Result(norm_u8(y)[0], [image_stage("z", "Pre-activation z", norm_u8(z)[0], f"range {z.min():.2f} … {z.max():.2f}"), plot_stage("curve", "f(z) and f′(z)", t, [("f(z)", f), ("f′(z)", d)], "The derivative decides how gradients flow in training.", "line", "z", "value"), image_stage("result", "Activated map", norm_u8(y)[0], f"range {y.min():.2f} … {y.max():.2f}")],
                  {"z_min": float(z.min()), "z_max": float(z.max()), "out_min": float(y.min()), "out_max": float(y.max()), "fraction_zeroed": float((y == 0).mean())}, [NOTRAIN])


@algo("pooling", compare=False, locality="Local: each output summarises a size×size window.", **C,
      params=[P.sel("kind", "Pooling", "max", [("max", "Max"), ("avg", "Average"), ("min", "Min")], "How each window is summarised."), P.int("size", "Window", 2, 2, 8, "Window side."), P.int("stride", "Stride", 2, 1, 8, "Step between windows.")],
      what="Pooling shrinks a feature map by summarising small windows - their maximum (strongest evidence) or average. It makes the representation smaller and tolerant to tiny shifts.",
      how=["Place a size×size window.", "Output the max / mean / min of its values.", "Move by the stride; repeat."], equations=[("Max pooling", r"y(i,j)=\max_{u,v<k}x(si+u,\,sj+v)"), ("Output size", r"n_{out}=\lfloor (n-k)/s\rfloor+1")], applications=["CNN downsampling"])
def pooling(img, p):
    from numpy.lib.stride_tricks import sliding_window_view
    k, s = p["size"], p["stride"]; s_ = img.astype(np.float64); ch = s_[..., None] if img.ndim == 2 else s_
    fn = {"max": np.max, "avg": np.mean, "min": np.min}[p["kind"]]
    out = np.stack([fn(sliding_window_view(ch[..., c], (k, k))[::s, ::s], axis=(2, 3)) for c in range(ch.shape[-1])], -1); out8 = u8(out[..., 0] if img.ndim == 2 else out)
    ref = None
    if s == k:
        hh, ww = (img.shape[0] // k) * k, (img.shape[1] // k) * k; fr = {"max": np.max, "avg": np.mean, "min": np.min}[p["kind"]]
        ref = block_reduce(img[:hh, :ww], (k, k) + ((1,) if img.ndim == 3 else ()), fr); ref = u8(ref)
    return Result(out8, [image_stage("result", "Pooled map", out8, f"{out8.shape[1]}×{out8.shape[0]} (from {img.shape[1]}×{img.shape[0]})."), image_stage("big", "Pooled map enlarged ×window for comparison", cv2.resize(out8, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST), "Nearest-neighbour enlargement, for viewing only.")],
                  {"output_shape": [out8.shape[1], out8.shape[0]], "reduction_factor": float(img.shape[0] * img.shape[1] / (out8.shape[0] * out8.shape[1])), "max_abs_diff_vs_skimage_block_reduce": None if ref is None or ref.shape != out8.shape else int(np.abs(ref.astype(int) - out8.astype(int)).max())})


@algo("flatten", compare=False, locality="Rearrangement only (no arithmetic).", **C, params=[P.int("grid", "Feature-map size (N×N)", 8, 2, 32, "The image is area-averaged to N×N first.")],
      what="Flatten unrolls a 2-D (or 3-D) feature map into one long vector so a fully-connected layer can read it. Nothing is calculated; values are only re-ordered row by row.",
      how=["Reduce the image to an N×N grid (area averaging).", "Read values row by row (and channel by channel).", "The vector length is N·N·C."], equations=[("Shape", r"(H,W,C)\ \longrightarrow\ H\cdot W\cdot C"), ("Index", r"v[\,(i\,W+j)\,C+c\,]=x[i,j,c]")], applications=["Between conv and dense layers"])
def flatten(img, p):
    n = p["grid"]; sm = cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA); v = sm.reshape(-1); strip = np.tile(v[None], (12, 1)); strip = cv2.resize(strip, (min(1200, len(v) * 6), 24), interpolation=cv2.INTER_NEAREST)
    return Result(cv2.resize(sm, (n * 16, n * 16), interpolation=cv2.INTER_NEAREST), [image_stage("grid", "N×N map (enlarged)", cv2.resize(sm, (n * 16, n * 16), interpolation=cv2.INTER_NEAREST), f"{n}×{n}×{1 if img.ndim == 2 else 3}"), image_stage("strip", "Flattened vector as a strip", strip, "Left to right = vector index."),
                                                    table_stage("first", "First values", ["index", "value"], [[i, int(x)] for i, x in enumerate(v[:12])], "Row-major order.")], {"input_shape": list(sm.shape), "vector_length": int(v.size), "first_value_matches_pixel_0_0": bool(v[0] == sm.reshape(-1, sm.shape[-1] if sm.ndim == 3 else 1)[0, 0])})


def _feat(img, n):
    return (cv2.resize(gray_u8(img), (n, n), interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0).reshape(-1)


@algo("fully_connected_layers", compare=False, locality="Global: every output sees every input.", **C, params=[P.int("grid", "Input grid N×N", 8, 4, 16, "Image reduced to N×N gray then flattened."), P.int("units", "Output units", 10, 2, 20, "Neurons in the layer."), P.bool("relu", "ReLU", True, "Apply ReLU.")],
      what="A fully-connected (dense) layer multiplies the input vector by a weight matrix: every output neuron is a weighted sum of every input. Here the weights are RANDOM with a fixed seed - the layer is untrained - to show the mechanics and shapes.",
      how=["Flatten the image to a vector x.", "Compute W·x + b.", "Apply the activation."], equations=[("Layer", r"y=\phi(Wx+b),\ W\in\mathbb R^{m\times n}"), ("Parameters", r"m\,n+m")], applications=["Classifier heads"], limitation="Weights are random (seed 0), not trained: the outputs carry no meaning about the image content.", simulated="Random untrained weights.")
def fc(img, p):
    x = _feat(img, p["grid"]); n = x.size; m = p["units"]; rng = np.random.default_rng(0); W = rng.normal(0, 1 / math.sqrt(n), (m, n)); b = np.zeros(m); z = W @ x + b; y = np.maximum(z, 0) if p["relu"] else z
    Wimg = cv2.resize(norm_u8(W)[0], (min(640, n * 8), m * 20), interpolation=cv2.INTER_NEAREST)
    return Result(bars_image(np.abs(y), range(m), "|output| per neuron"), [image_stage("W", "Weight matrix W (random, untrained)", Wimg, f"{m}×{n}; brightness = weight value."), image_stage("result", "Layer output", bars_image(np.abs(y), range(m), "|output| per neuron"), "Outputs are meaningless numbers because W is random."),
                                                                             table_stage("o", "Outputs", ["neuron", "z = Wx+b", "output"], [[i, f"{z[i]:.4f}", f"{y[i]:.4f}"] for i in range(m)], "z and activation.")], {"input_length": n, "weights": int(W.size), "parameters": int(W.size + m), "max_abs_diff_vs_float32_matmul": float(np.abs(z - (W.astype(np.float32) @ x.astype(np.float32))).max())}, ["Random untrained weights (seed 0)."])


@algo("softmax", compare=False, locality="Global over the vector of scores.", **C, params=[P.int("k", "Classes", 6, 2, 12, "Number of scores."), P.num("temp", "Temperature T", 1.0, 0.1, 5.0, "Higher T flattens the probabilities.", 0.1)],
      what="Softmax turns a vector of raw scores (logits) into probabilities that are positive and sum to 1. The largest score gets the largest probability; temperature controls how sharp the choice is. The scores here come from an untrained random dense layer on your image.",
      how=["Take scores z.", "Subtract max(z) for numerical stability.", "Exponentiate and divide by the sum."], equations=[("Softmax", r"p_i=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}"), ("Stable form", r"p_i=\frac{e^{(z_i-\max z)/T}}{\sum_j e^{(z_j-\max z)/T}}")], applications=["Classification outputs"], simulated="Scores come from an untrained random layer, so the 'classes' are not real categories.", limitation="Illustrates the function only.")
def softmaxf(img, p):
    x = _feat(img, 8); rng = np.random.default_rng(1); W = rng.normal(0, 1, (p["k"], x.size)) / math.sqrt(x.size) * 6; z = W @ x
    e = np.exp((z - z.max()) / p["temp"]); pr = e / e.sum(); ref = sp_softmax(z / p["temp"])
    return Result(bars_image(pr, range(p["k"]), "probability"), [image_stage("result", "Probabilities", bars_image(pr, range(p["k"]), "probability"), "Sum to exactly 1."), table_stage("t", "Scores → probabilities", ["class", "z", "p"], [[i, f"{z[i]:.4f}", f"{pr[i]:.5f}"] for i in range(p["k"])], "Computed with the stable formula.")],
                  {"sum_of_probabilities": float(pr.sum()), "argmax": int(pr.argmax()), "max_abs_diff_vs_scipy": float(np.abs(pr - ref).max()), "entropy_nats": float(-(pr * np.log(pr + 1e-300)).sum())}, ["Scores come from random untrained weights."])


@algo("neurons", requires="gray", compare=False, locality="Local: each neuron looks at a 3×3 patch.", **C,
      params=[FILTER_PARAM, P.num("bias", "Bias b", 0.0, -2.0, 2.0, "Shifts the neuron's threshold.", 0.05), P.sel("fn", "Activation", "sigmoid", [("relu", "ReLU"), ("sigmoid", "Sigmoid"), ("tanh", "tanh")], "Non-linearity."), P.num("gain", "Weight gain", 1.0, 0.1, 8.0, "Scales all weights.", 0.1)],
      what="An artificial neuron computes a weighted sum of its inputs plus a bias and passes it through an activation: a = f(w·x + b). A convolutional layer is just the same neuron applied to every 3×3 patch.",
      how=["Take a 3×3 patch x.", "z = Σ wᵢxᵢ + b.", "a = f(z).", "Repeat for every patch to form an activation map."], equations=[("Neuron", r"a=f\big(\mathbf w\cdot\mathbf x+b\big)")], applications=["Building block of all networks"], limitation=NOTRAIN, inspect=lambda src, p, x, y, out: _neuron_inspect(src, p, x, y, out))
def neuron(img, p):
    K = np.array(FILTERS[p["filter"]][1], float) * p["gain"]; a = G01(img); z = ndimage.correlate(a, K, mode="reflect") + p["bias"]; y = act(p["fn"], z)
    return Result(norm_u8(y)[0], [matrix_stage("w", "Neuron weights", K, "3×3 weights (fixed by hand).", None, ".3f"), image_stage("z", "Pre-activation z (min-max scaled)", norm_u8(z)[0], f"range {z.min():.2f} … {z.max():.2f}"), image_stage("result", "Activation a = f(z)", norm_u8(y)[0], f"range {y.min():.2f} … {y.max():.2f}")],
                  {"z_min": float(z.min()), "z_max": float(z.max()), "a_min": float(y.min()), "a_max": float(y.max())}, [NOTRAIN])


def _neuron_inspect(src, p, x, y, out):
    K = np.array(FILTERS[p["filter"]][1], float) * p["gain"]; a = G01(src); pad_ = np.pad(a, 1, mode="symmetric")[y:y + 3, x:x + 3]
    z = float((K * pad_).sum() + p["bias"]); v = float(act(p["fn"], np.array([z]))[0])
    return {"lines": [f"z = Σ w·x + b = {z:.6f}", f"a = {p['fn']}(z) = {v:.6f}"], "tables": [{"title": "Patch x (0-1)", "matrix": pad_.tolist(), "fmt": ".3f"}, {"title": "Weights w", "matrix": K.tolist(), "fmt": ".3f"}], "verified": None}


def _pixel_features(img):
    g = G01(gray_u8(img)); gx = ndimage.sobel(g, 1) / 8; gy = ndimage.sobel(g, 0) / 8; mag = np.hypot(gx, gy)
    f1 = g; f2 = np.clip(mag / (mag.max() + 1e-12), 0, 1); T, _ = cv2.threshold(gray_u8(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return np.stack([f1, f2], -1), (gray_u8(img) > T).astype(np.float64), T


def _scatter(X, y, w, b, size=360):
    im = np.full((size, size, 3), 252, np.uint8)
    for (a, c), l in zip(X[:600], y[:600]): cv2.circle(im, (int(a * (size - 20)) + 10, int((1 - c) * (size - 20)) + 10), 2, (201, 107, 66) if l > 0.5 else (87, 148, 122), -1)
    if abs(w[1]) > 1e-9:
        pts = [(int(x0 * (size - 20) + 10), int((1 - (-(w[0] * x0 + b) / w[1])) * (size - 20) + 10)) for x0 in (0.0, 1.0)]; cv2.line(im, pts[0], pts[1], (41, 43, 40), 2, cv2.LINE_AA)
    elif abs(w[0]) > 1e-9: xx = int(-b / w[0] * (size - 20) + 10); cv2.line(im, (xx, 0), (xx, size), (41, 43, 40), 2)
    cv2.putText(im, "x: intensity  y: gradient", (12, size - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (41, 43, 40), 1, cv2.LINE_AA); return im


@algo("perceptron", compare=False, locality="Global: trained from pixels sampled over the whole image.", **C,
      params=[P.int("epochs", "Epochs", 20, 1, 200, "Passes over the training sample."), P.num("lr", "Learning rate", 0.1, 0.001, 1.0, "Step size of each update.", 0.01), P.int("n", "Training pixels", 1000, 50, 5000, "Randomly sampled pixels (seed 0).")],
      what="The perceptron is the simplest learning neuron: it draws a straight line separating two classes and nudges the line whenever it misclassifies a sample. Here each pixel is described by (intensity, edge strength) and labelled bright/dark by Otsu's threshold, then the perceptron really trains on a sample.",
      how=["Sample pixels; features x = (intensity, gradient magnitude).", "Prediction = step(w·x + b).", "On a mistake: w ← w + η(y − ŷ)x, b ← b + η(y − ŷ).", "After training, classify every pixel."], equations=[("Prediction", r"\hat y=\mathbb 1[\mathbf w\cdot\mathbf x+b>0]"), ("Update", r"\mathbf w\leftarrow\mathbf w+\eta\,(y-\hat y)\,\mathbf x")], applications=["Linear classification", "History of neural networks"],
      limitation="Labels come from Otsu thresholding of the same image, so the task is easy and the weights are specific to this image.")
def perceptron(img, p):
    X, Y, T = _pixel_features(img); h, w_ = Y.shape; rng = np.random.default_rng(0); idx = rng.choice(h * w_, min(p["n"], h * w_), replace=False)
    Xs, Ys = X.reshape(-1, 2)[idx], Y.reshape(-1)[idx]; w = np.zeros(2); b = 0.0; accs = []; errs = []
    for ep in range(p["epochs"]):
        e = 0
        for xi, yi in zip(Xs, Ys):
            yh = 1.0 if xi @ w + b > 0 else 0.0
            if yh != yi: w += p["lr"] * (yi - yh) * xi; b += p["lr"] * (yi - yh); e += 1
        errs.append(e); accs.append(float((((Xs @ w + b) > 0) == (Ys > 0.5)).mean()))
    pred = (X.reshape(-1, 2) @ w + b > 0).reshape(h, w_); out = (pred * 255).astype(np.uint8); acc = float((pred == (Y > 0.5)).mean())
    return Result(out, [image_stage("scatter", "Training sample and learned line", _scatter(Xs, Ys, w, b), "Orange = bright class, green = dark class; the line is w·x + b = 0."), plot_stage("curve", "Training accuracy per epoch", np.arange(1, len(accs) + 1), [("accuracy", accs), ("mistakes / n", np.array(errs) / len(Xs))], "Updates happen only on mistakes.", "line", "epoch", "value"), image_stage("result", "Classification of every pixel", out, f"Agreement with Otsu mask: {acc * 100:.1f}%.")],
                  {"w": w.tolist(), "bias": b, "final_training_accuracy": accs[-1], "agreement_with_otsu_mask_all_pixels": acc, "otsu_T": float(T), "mistakes_last_epoch": errs[-1]})


@algo("forward_propagation", compare=False, locality="Global: a patch is fed through all layers.", **C,
      params=[P.int("x", "Patch X (% of width)", 50, 0, 100, "Patch position."), P.int("y", "Patch Y (% of height)", 50, 0, 100, "Patch position."), P.int("hidden", "Hidden units", 8, 2, 16, "Units in the hidden layer.")],
      what="Forward propagation pushes an input through a network layer by layer: multiply by weights, add bias, apply activation, pass on. Here an 8×8 patch of your image is fed through a small 2-layer network with random, untrained weights, and every intermediate vector is shown.",
      how=["Take an 8×8 gray patch → 64 inputs.", "h = ReLU(W₁x + b₁).", "o = W₂h + b₂ (4 outputs).", "p = softmax(o)."], equations=[("Layer 1", r"h=\max(0,W_1x+b_1)"), ("Layer 2", r"o=W_2h+b_2"), ("Output", r"p=\operatorname{softmax}(o)")], applications=["Understanding inference"], limitation="Random untrained weights (seed 3): output probabilities are not meaningful.", simulated="Random untrained weights.")
def forward(img, p):
    g = G01(gray_u8(img)); H, W = g.shape; cx, cy = int(p["x"] / 100 * (W - 8)), int(p["y"] / 100 * (H - 8)); patch = g[cy:cy + 8, cx:cx + 8]; x = patch.reshape(-1)
    rng = np.random.default_rng(3); W1 = rng.normal(0, 1 / 8, (p["hidden"], 64)); b1 = rng.normal(0, 0.1, p["hidden"]); W2 = rng.normal(0, 1 / math.sqrt(p["hidden"]), (4, p["hidden"])); b2 = np.zeros(4)
    z1 = W1 @ x + b1; h = np.maximum(z1, 0); o = W2 @ h + b2; pr = sp_softmax(o)
    ov = rgb_u8(img).copy(); cv2.rectangle(ov, (cx, cy), (cx + 8, cy + 8), (201, 107, 66), max(1, W // 200))
    return Result(ov, [image_stage("patch", "Input patch (enlarged)", cv2.resize(u8(patch * 255), (160, 160), interpolation=cv2.INTER_NEAREST), "64 inputs."), matrix_stage("z1", "Hidden pre-activation z₁ = W₁x + b₁", z1[None], "Hidden units.", None, ".3f"), matrix_stage("h", "Hidden activation h = ReLU(z₁)", h[None], "Negative values were zeroed.", None, ".3f"),
                       matrix_stage("o", "Outputs o = W₂h + b₂", o[None], "4 scores.", None, ".3f"), image_stage("result", "Patch location / output probabilities", bars_image(pr, range(4), "softmax"), "Random network → meaningless 'classes'.")],
                  {"patch_origin": [cx, cy], "probabilities": pr.tolist(), "probabilities_sum": float(pr.sum()), "active_hidden_units": int((h > 0).sum())}, ["Random untrained weights (seed 3)."])


@algo("backpropagation_basics", compare=False, locality="Global: trained on pixels sampled over the whole image.", **C,
      params=[P.int("hidden", "Hidden units", 6, 2, 16, "tanh units."), P.int("epochs", "Epochs", 300, 10, 2000, "Full-batch gradient-descent steps."), P.num("lr", "Learning rate", 0.5, 0.01, 2.0, "Gradient step size.", 0.01)],
      what="Backpropagation computes how the loss changes with every weight by applying the chain rule backwards through the network; gradient descent then nudges the weights downhill. Here a tiny 2-input network is really trained on pixels of your image, and its hand-derived gradients are checked against finite differences.",
      how=["Forward: a = tanh(W₁x + b₁), ŷ = σ(W₂a + b₂).", "Loss = binary cross-entropy.", "Backward: δ₂ = ŷ − y, δ₁ = (W₂ᵀδ₂) ⊙ (1 − a²).", "Update weights; repeat. Verify gradients numerically."], equations=[("Output error", r"\delta_2=\hat y-y"), ("Hidden error", r"\delta_1=(W_2^{T}\delta_2)\odot(1-a^2)"), ("Weight gradient", r"\frac{\partial L}{\partial W_1}=\frac1N\,\delta_1x^{T}"), ("Gradient check", r"\frac{L(w+\epsilon)-L(w-\epsilon)}{2\epsilon}\approx\frac{\partial L}{\partial w}")],
      applications=["How every network is trained"], limitation="Task: predict the Otsu bright/dark label of a pixel from (intensity, edge strength). It is easy by design; the point is the mechanics.")
def backprop(img, p):
    X, Y, T = _pixel_features(img); h_, w_ = Y.shape; rng = np.random.default_rng(0); idx = rng.choice(h_ * w_, min(2000, h_ * w_), replace=False)
    Xs = X.reshape(-1, 2)[idx]; Ys = Y.reshape(-1)[idx]; N = len(Xs); m = p["hidden"]
    W1 = rng.normal(0, 0.8, (m, 2)); b1 = np.zeros(m); W2 = rng.normal(0, 0.8, m); b2 = 0.0
    def fwd(W1, b1, W2, b2, X):
        a = np.tanh(X @ W1.T + b1); z = a @ W2 + b2; return a, expit(z)
    def loss(W1, b1, W2, b2):
        _, yh = fwd(W1, b1, W2, b2, Xs); yh = np.clip(yh, 1e-12, 1 - 1e-12); return float(-(Ys * np.log(yh) + (1 - Ys) * np.log(1 - yh)).mean())
    def grads(W1, b1, W2, b2):
        a, yh = fwd(W1, b1, W2, b2, Xs); d2 = (yh - Ys) / N; gW2 = a.T @ d2; gb2 = d2.sum(); d1 = np.outer(d2, W2) * (1 - a ** 2); return d1.T @ Xs, d1.sum(0), gW2, gb2
    g0 = grads(W1, b1, W2, b2); eps = 1e-5; maxrel = 0.0
    for arr, gi in ((W1, g0[0]), (W2, g0[2])):
        for _ in range(6):
            ix = tuple(rng.integers(0, s) for s in arr.shape); old = arr[ix]; arr[ix] = old + eps; lp = loss(W1, b1, W2, b2); arr[ix] = old - eps; lm = loss(W1, b1, W2, b2); arr[ix] = old
            num = (lp - lm) / (2 * eps); an = gi[ix]; maxrel = max(maxrel, abs(num - an) / max(1e-8, abs(num) + abs(an)))
    hist = []
    for ep in range(p["epochs"]):
        gW1, gb1, gW2, gb2 = grads(W1, b1, W2, b2); W1 -= p["lr"] * gW1; b1 -= p["lr"] * gb1; W2 -= p["lr"] * gW2; b2 -= p["lr"] * gb2; hist.append(loss(W1, b1, W2, b2))
    _, yh = fwd(W1, b1, W2, b2, X.reshape(-1, 2)); pred = (yh.reshape(h_, w_) > 0.5); out = (pred * 255).astype(np.uint8); acc = float((pred == (Y > 0.5)).mean())
    return Result(out, [plot_stage("loss", "Training loss", np.arange(1, len(hist) + 1), [("cross-entropy", hist)], "Loss falls as weights follow the negative gradient.", "line", "epoch", "loss"), image_stage("prob", "Predicted probability map", u8(yh.reshape(h_, w_) * 255), "Network output for every pixel."), image_stage("result", "Thresholded prediction (p > 0.5)", out, f"Agreement with Otsu mask: {acc * 100:.1f}%.")],
                  {"initial_loss": hist[0], "final_loss": hist[-1], "agreement_with_otsu_mask_all_pixels": acc, "gradient_check_max_relative_error": maxrel, "gradient_check_passed": bool(maxrel < 1e-4), "parameters": int(W1.size + b1.size + W2.size + 1)})

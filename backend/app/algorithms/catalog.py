"""Catalog of the planned VisionLab algorithm library.

Every entry here is registered with status="planned": it appears in the library
so the roadmap is visible, but it is clearly marked as NOT implemented and has no
workspace. When an algorithm gets a real implementation, its module registers an
``AlgorithmImpl`` with the same id and the status flips to "implemented".

Line format:  Name | difficulty(1-3) | one-line summary | mathematical concept
"""
from __future__ import annotations

from ..core.registry import AlgorithmMeta, Category, registry, slugify

_D = {1: "beginner", 2: "intermediate", 3: "advanced"}

# (letter, id, name, blurb, default visualizations, entries)
_CATALOG = [
 ("A", "fundamentals", "Image Fundamentals",
  "What an image actually is: pixels, channels, color models, sampling and interpolation.",
  ["pixel_grid", "pixel_inspector", "channel_viewer", "histogram"], """
Pixel Representation|1|An image is a grid of numeric samples.|I(x, y) ∈ {0..255}
Image Coordinates|1|Row/column addressing and the origin convention.|(x, y) → array[y, x]
Image Resolution|1|Pixel count versus visible detail.|W × H samples
RGB and BGR Color Models|1|Additive color and channel ordering.|I = (R, G, B)
Grayscale Conversion|1|Collapse color to luminance.|Y = 0.299R + 0.587G + 0.114B
HSV and HSL|2|Hue, saturation and value/lightness spaces.|Cylindrical RGB transform
CMYK Basics|2|Subtractive color model used in print.|K = 1 − max(R,G,B)
Binary Images|1|Two-level images and masks.|I ∈ {0, 1}
Bit Depth|1|Number of intensity levels per sample.|L = 2^b levels
Image Channels|1|Separate planes of an image.|I = [C₁ … Cₙ]
Sampling|1|Discretising space into pixels.|Nyquist sampling
Quantization|1|Discretising intensity into levels.|q = round(I / Δ) · Δ
Image Histograms|1|Distribution of intensity values.|h(k) = #{I = k}
Image Interpolation|2|Estimating values between pixels.|Weighted neighbourhood average
Nearest-Neighbor Interpolation|1|Copy the closest pixel.|I'(x) = I(round(x))
Bilinear Interpolation|2|Linear blend of 4 neighbours.|Bilinear weights
Bicubic Interpolation|2|Cubic blend of 16 neighbours.|Cubic convolution kernel
"""),
 ("B", "spatial_filtering", "Spatial Filtering",
  "Convolution-style filters that smooth, sharpen and enhance using pixel neighbourhoods.",
  ["image_pair", "kernel_matrix", "kernel_heatmap", "neighborhood_inspector", "calculation_table", "difference_image"], """
Mean Filter|1|Replace each pixel by its neighbourhood average.|Equal-weight convolution
Gaussian Blur|1|Smooth with a bell-shaped weighted average.|G(x,y)=exp(−(x²+y²)/2σ²)/2πσ²
Median Filter|1|Replace each pixel by the neighbourhood median.|Order statistic
Bilateral Filter|3|Edge-preserving smoothing.|Spatial × range Gaussian weights
Box Filter|1|Unnormalised/normalised neighbourhood sum.|Rectangular kernel
Laplacian Filter|2|Second-derivative edge/detail enhancer.|∇²I = Ixx + Iyy
Sharpening Filter|1|Boost local contrast around edges.|I + k·(I − blur)
Unsharp Masking|2|Subtract a blurred copy to sharpen.|I + a(I − G*I)
High-pass Filtering|2|Keep only fast intensity changes.|I − lowpass(I)
Low-pass Filtering|1|Keep only slow intensity changes.|Weighted averaging
Emboss Filter|1|Directional relief effect.|Asymmetric difference kernel
Custom Convolution Kernel|2|Apply your own kernel.|(I ∗ K)(x,y)=ΣΣ K·I
"""),
 ("C", "edge_detection", "Edge Detection",
  "Finding where intensity changes: gradients, zero-crossings and multi-stage detectors.",
  ["image_pair", "gradient_maps", "stage_timeline", "histogram"], """
Roberts Cross|2|Smallest diagonal gradient operator.|2×2 diagonal differences
Prewitt X and Y|2|Uniform-weight gradient kernels.|Smoothed first derivative
Sobel X and Y|2|Gaussian-like weighted gradient kernels.||∇I| = √(Gx² + Gy²)
Scharr|2|Rotation-accurate gradient kernels.|Optimised 3×3 derivative
Laplacian|2|Isotropic second derivative.|∇²I
Laplacian of Gaussian|3|Blur then Laplacian.|∇²(G∗I)
Canny Edge Detection|3|Gradient, non-max suppression, hysteresis.|Multi-stage edge detector
"""),
 ("D", "segmentation", "Thresholding and Segmentation",
  "Splitting an image into meaningful regions.",
  ["image_pair", "histogram", "mask_overlay", "contour_overlay"], """
Binary Thresholding|1|Pixels above T become foreground.|I > T ? max : 0
Binary Inverse Thresholding|1|Inverse of binary thresholding.|I > T ? 0 : max
Truncation|1|Clip values above T.|min(I, T)
To-Zero|1|Zero everything below T.|I > T ? I : 0
Adaptive Thresholding|2|Local, per-region threshold.|T(x,y) = mean(N(x,y)) − C
Otsu Thresholding|2|Threshold that maximises class separation.|argmax σ²_between
K-Means Segmentation|2|Cluster pixels by color.|Minimise Σ‖x − μ‖²
Watershed|3|Flood-fill from markers on a gradient landscape.|Topographic flooding
Region Growing|2|Grow regions from seeds by similarity.||I(p) − I(seed)| < ε
Contour Detection|2|Trace region boundaries.|Border following
"""),
 ("E", "morphology", "Mathematical Morphology",
  "Shape-based operations using structuring elements.",
  ["image_pair", "structuring_element", "neighborhood_inspector", "mask_overlay"], """
Erosion|1|Shrink bright regions.|(A ⊖ B) = min over B
Dilation|1|Grow bright regions.|(A ⊕ B) = max over B
Opening|2|Erosion then dilation.|A ∘ B = (A ⊖ B) ⊕ B
Closing|2|Dilation then erosion.|A • B = (A ⊕ B) ⊖ B
Morphological Gradient|2|Dilation minus erosion.|(A ⊕ B) − (A ⊖ B)
Top Hat|2|Image minus opening.|A − (A ∘ B)
Black Hat|2|Closing minus image.|(A • B) − A
Hit-or-Miss|3|Find exact shape patterns.|(A ⊖ B₁) ∩ (Aᶜ ⊖ B₂)
"""),
 ("F", "enhancement", "Image Enhancement and Restoration",
  "Improving contrast, color and quality; modelling and removing noise.",
  ["image_pair", "histogram", "transfer_curve", "difference_image"], """
Brightness Adjustment|1|Add a constant to intensity.|I' = I + b
Contrast Adjustment|1|Scale intensities around a pivot.|I' = a·I + b
Gamma Correction|1|Non-linear intensity mapping.|I' = 255·(I/255)^γ
Histogram Equalization|2|Flatten the intensity distribution.|T(k) = round((L−1)·CDF(k))
CLAHE|3|Local, clip-limited equalization.|Tile-wise CDF mapping
White Balance|2|Remove color casts.|Per-channel gain
Gaussian Noise|1|Additive normal noise.|I + N(0, σ²)
Salt-and-Pepper Noise|1|Random black/white pixels.|Bernoulli corruption
Poisson Noise|2|Signal-dependent shot noise.|I ~ Poisson(λ)
Image Denoising|2|Reduce noise while keeping detail.|Filtering / non-local means
Basic Deblurring|3|Undo a known blur.|Wiener deconvolution
Image Quality Metrics|2|PSNR, SSIM and SNR.|PSNR = 10·log₁₀(255²/MSE)
"""),
 ("G", "geometry", "Geometric Transformations",
  "Moving, rotating, scaling and warping image coordinates.",
  ["image_pair", "coordinate_grid", "matrix_viewer", "point_correspondence"], """
Translation|1|Shift the image.|x' = x + tx
Rotation|1|Rotate about a point.|R(θ) matrix
Scaling|1|Resize by a factor.|x' = s·x
Reflection|1|Mirror across an axis.|x' = −x
Shearing|2|Slant the image.|Shear matrix
Affine Transformation|2|Linear map plus translation.|x' = Ax + t
Perspective Transformation|3|Projective warp of a quadrilateral.|3×3 projective matrix
Homography|3|Plane-to-plane mapping.|x' ~ Hx
Image Warping|2|Resample under a mapping.|Inverse mapping + interpolation
"""),
 ("H", "frequency", "Frequency Domain",
  "Looking at images as sums of sinusoids.",
  ["image_pair", "spectrum", "frequency_mask", "stage_timeline"], """
Discrete Fourier Transform|3|Decompose a signal into frequencies.|F(u)=Σ f(x)e^(−i2πux/N)
2D FFT|3|Fast 2D frequency transform.|Separable DFT
Magnitude Spectrum|2|Strength of each frequency.||F(u,v)|
Phase Spectrum|3|Alignment of each frequency.|arg F(u,v)
Frequency Shifting|2|Centre the zero frequency.|(−1)^(x+y) modulation
Ideal Low-pass Filter|2|Hard cut-off in frequency.|H = 1 if D ≤ D₀
Ideal High-pass Filter|2|Remove low frequencies.|H = 1 if D > D₀
Gaussian Frequency Filter|2|Smooth cut-off in frequency.|H = exp(−D²/2D₀²)
Butterworth Filter|3|Controllable roll-off.|H = 1/(1+(D/D₀)^2n)
Inverse Fourier Transform|3|Reconstruct from frequencies.|f = F⁻¹{F}
DCT Basics|3|Cosine transform used in JPEG.|Σ f cos(π(2x+1)u/2N)
"""),
 ("I", "features", "Feature Detection and Matching",
  "Finding distinctive points and matching them between images.",
  ["image_pair", "keypoints", "match_lines"], """
Harris Corner Detection|3|Corners from the structure tensor.|R = det(M) − k·tr(M)²
Shi-Tomasi|3|Corners from the smaller eigenvalue.|min(λ₁, λ₂)
FAST|3|Fast corner test on a pixel ring.|Contiguous-arc intensity test
SIFT|3|Scale-invariant keypoints and descriptors.|Difference-of-Gaussians
ORB|3|Fast binary keypoints and descriptors.|oFAST + rBRIEF
Feature Descriptors|3|Numeric signature of a keypoint.|Gradient histograms
Brute Force Matching|2|Compare every descriptor pair.|Nearest-neighbour distance
FLANN Matching|3|Approximate nearest neighbours.|k-d tree search
RANSAC|3|Robust model fitting.|Random consensus sampling
"""),
 ("J", "detection", "Object Detection",
  "Locating objects with boxes, scores and classic or learned detectors.",
  ["image_pair", "bounding_boxes", "iou_calculator"], """
Sliding Window|2|Scan a window across the image.|Exhaustive position search
Image Pyramids|2|Multi-scale image stack.|Repeated blur + downsample
HOG|3|Histograms of oriented gradients.|Cell gradient histograms
Non-Maximum Suppression|2|Remove overlapping duplicates.|IoU-based pruning
Intersection over Union|1|Box overlap measure.|IoU = |A∩B| / |A∪B|
Anchor Boxes|2|Prior boxes at fixed scales.|Box parameterisation
Bounding Box Regression|3|Learn box corrections.|Offset regression
R-CNN Family|3|Region proposals plus a CNN.|Two-stage detection
YOLO|3|Single-pass real-time detection.|Grid regression
SSD|3|Multi-scale single-shot detection.|Default boxes per layer
"""),
 ("K", "cnn", "CNN and Deep Learning Fundamentals",
  "How neural networks process images, layer by layer.",
  ["tensor_viewer", "feature_maps", "architecture_diagram"], """
Perceptron|1|Single linear threshold unit.|y = f(w·x + b)
Neurons|1|Weighted sum plus activation.|a = σ(w·x + b)
Convolution|2|Learned sliding filters.|(I ∗ K)(x,y)
Feature Maps|2|Outputs of convolution layers.|Activation tensors
Stride|1|Step size of the sliding window.|out = ⌊(n−k)/s⌋+1
Padding|1|Border handling for convolutions.|out = n + 2p − k + 1
Activation Functions|1|Non-linearities.|ReLU, sigmoid, tanh
Pooling|1|Downsample feature maps.|max / mean over a window
Flatten|1|Reshape a tensor to a vector.|(C,H,W) → C·H·W
Fully Connected Layers|2|Dense matrix product.|y = Wx + b
Softmax|2|Scores to probabilities.|e^zᵢ / Σ e^zⱼ
Forward Propagation|2|Run an input through the network.|Composition of layers
Backpropagation Basics|3|Gradients via chain rule.|∂L/∂w
Transfer Learning|3|Reuse pretrained features.|Fine-tuning
VGG|3|Deep stacks of 3×3 convolutions.|Architecture
ResNet|3|Residual skip connections.|y = F(x) + x
MobileNet|3|Depthwise separable convolutions.|Factorised convolution
"""),
 ("L", "classification", "Image Classification Experiments",
  "Classify images with pretrained models and inspect what they used.",
  ["top_k_predictions", "feature_maps"], """
Pretrained Classification|2|Top-K predictions from a pretrained model.|Softmax probabilities
Architecture Comparison|3|Compare models on one image.|Model ensembles of views
Activation Inspection|3|Look at internal activations.|Layer outputs
"""),
 ("M", "video", "Video Processing and Object Tracking",
  "Motion across frames.",
  ["frame_timeline", "motion_vectors", "trajectories"], """
Video Frame Extraction|1|Split a video into frames.|Temporal sampling
Background Subtraction|2|Separate moving foreground.||I − B| > T
Lucas-Kanade Optical Flow|3|Sparse motion estimation.|Least-squares flow equation
Dense Optical Flow|3|Per-pixel motion field.|Farneback polynomial expansion
Object Tracking|2|Follow objects over time.|Frame-to-frame association
Kalman Filter|3|Predict-and-correct state estimation.|Linear Gaussian filter
Centroid Tracking|2|Match objects by centroid distance.|Nearest-centroid assignment
SORT Fundamentals|3|Kalman + Hungarian tracking.|Assignment problem
Trajectory Visualization|1|Paths of tracked objects.|Position history
"""),
 ("N", "stitching", "Image Stitching and Panorama",
  "Combining overlapping images.",
  ["image_pair", "match_lines", "matrix_viewer"], """
Stitching Feature Detection|3|Keypoints in overlapping images.|SIFT / ORB
Stitching Feature Matching|3|Correspondences across images.|Descriptor distance
Homography Estimation|3|Fit the plane-to-plane map.|DLT + RANSAC
Stitching Image Warping|3|Project onto a common canvas.|Inverse warp
Image Blending|3|Hide seams.|Feather / multiband blending
Panorama Generation|3|End-to-end stitching.|Full pipeline
"""),
 ("O", "stereo3d", "Stereo Vision and 3D Computer Vision",
  "Recovering depth and geometry from cameras.",
  ["matrix_viewer", "epipolar_lines", "point_cloud"], """
Stereo Camera Fundamentals|2|Two views, one scene.|Baseline geometry
Camera Calibration|3|Estimate camera parameters.|Zhang's method
Intrinsic Parameters|2|Focal length and principal point.|K matrix
Extrinsic Parameters|2|Camera pose.|[R | t]
Epipolar Geometry|3|Constraint between two views.|x'ᵀ F x = 0
Stereo Rectification|3|Align epipolar lines.|Rectifying homographies
Disparity Maps|2|Pixel shift between views.|d = xₗ − xᵣ
Depth Estimation|3|Distance from disparity.|Z = f·B / d
Point Clouds|2|3D points from depth.|Back-projection
3D Transformations|2|Rigid motion in 3D.|4×4 homogeneous matrices
Projection Matrices|3|3D to 2D mapping.|P = K[R | t]
"""),
 ("P", "advanced", "Advanced Computer Vision",
  "Transformers, segmentation networks and embeddings.",
  ["attention_map", "mask_overlay", "embedding_similarity"], """
Vision Transformers|3|Transformers applied to image patches.|Self-attention over patches
Image Patches|2|Split an image into tokens.|Patch tiling
Patch Embeddings|3|Project patches to vectors.|Linear projection
Positional Embeddings|3|Encode patch position.|Learned / sinusoidal
Self-Attention|3|Weigh tokens by relevance.|softmax(QKᵀ/√d)V
Attention Maps|3|Where the model looks.|Attention weights
Semantic Segmentation|3|Class label per pixel.|Dense classification
Instance Segmentation|3|Separate each object.|Mask prediction
Panoptic Segmentation|3|Semantic + instance.|Unified labelling
U-Net|3|Encoder-decoder with skips.|Skip connections
Mask R-CNN|3|Detection plus masks.|RoI heads
Grad-CAM|3|Gradient-weighted class activation.|αₖ = mean ∂y/∂Aᵏ
Class Activation Maps|3|Evidence for a class.|Weighted feature maps
Image Embeddings|3|Images as vectors.|Metric space
Similarity Search|2|Nearest embedding lookup.|Cosine similarity
Contrastive Learning|3|Learn by comparing pairs.|InfoNCE loss
"""),
]


def build_catalog() -> None:
    for letter, cid, name, blurb, viz, body in _CATALOG:
        registry.add_category(Category(id=cid, letter=letter, name=name, blurb=blurb))
        for line in body.strip().splitlines():
            parts = [p.strip() for p in line.split("|")]
            # math concept may itself contain '|' (e.g. |∇I|); re-join the tail
            nm, diff, summary = parts[0], int(parts[1]), parts[2]
            concept = "|".join(parts[3:]).strip()
            registry.add_meta(AlgorithmMeta(
                id=slugify(nm), name=nm, category_id=cid, difficulty=_D[diff],
                summary=summary, math_concept=concept, status="planned",
                visualizations=list(viz),
            ))

# Algorithm status

Generated from the live registry: **120 of 167** catalogue entries are implemented; the rest are *planned* and clearly marked as such in the app (they have no workspace and the API answers `501`).

Legend: **implemented** = real backend computation from your image with stages, pixel inspector and tests. *Planned* = listed in the library only.

| Category | Implemented | Planned |
|---|---|---|
| Image Fundamentals | 17 | 0 |
| Spatial Filtering | 12 | 0 |
| Edge Detection | 7 | 0 |
| Thresholding and Segmentation | 10 | 0 |
| Mathematical Morphology | 8 | 0 |
| Image Enhancement and Restoration | 12 | 0 |
| Geometric Transformations | 9 | 0 |
| Frequency Domain | 11 | 0 |
| Feature Detection and Matching | 8 | 1 |
| Object Detection | 7 | 3 |
| CNN and Deep Learning Fundamentals | 13 | 4 |
| Image Classification Experiments | 0 | 3 |
| Video Processing and Object Tracking | 0 | 9 |
| Image Stitching and Panorama | 6 | 0 |
| Stereo Vision and 3D Computer Vision | 0 | 11 |
| Advanced Computer Vision | 0 | 16 |

## Per category

### Image Fundamentals

**Implemented (17):** Pixel Representation, Image Coordinates, Image Resolution, RGB and BGR Color Models, Grayscale Conversion, HSV and HSL, CMYK Basics, Binary Images, Bit Depth, Image Channels, Sampling, Quantization, Image Histograms, Image Interpolation, Nearest-Neighbor Interpolation, Bilinear Interpolation, Bicubic Interpolation

### Spatial Filtering

**Implemented (12):** Mean Filter, Gaussian Blur, Median Filter, Bilateral Filter, Box Filter, Laplacian Filter, Sharpening Filter, Unsharp Masking, High-pass Filtering, Low-pass Filtering, Emboss Filter, Custom Convolution Kernel

### Edge Detection

**Implemented (7):** Roberts Cross, Prewitt X and Y, Sobel X and Y, Scharr, Laplacian, Laplacian of Gaussian, Canny Edge Detection

### Thresholding and Segmentation

**Implemented (10):** Binary Thresholding, Binary Inverse Thresholding, Truncation, To-Zero, Adaptive Thresholding, Otsu Thresholding, K-Means Segmentation, Watershed, Region Growing, Contour Detection

### Mathematical Morphology

**Implemented (8):** Erosion, Dilation, Opening, Closing, Morphological Gradient, Top Hat, Black Hat, Hit-or-Miss

### Image Enhancement and Restoration

**Implemented (12):** Brightness Adjustment, Contrast Adjustment, Gamma Correction, Histogram Equalization, CLAHE, White Balance, Gaussian Noise, Salt-and-Pepper Noise, Poisson Noise, Image Denoising, Basic Deblurring, Image Quality Metrics

### Geometric Transformations

**Implemented (9):** Translation, Rotation, Scaling, Reflection, Shearing, Affine Transformation, Perspective Transformation, Homography, Image Warping

### Frequency Domain

**Implemented (11):** Discrete Fourier Transform, 2D FFT, Magnitude Spectrum, Phase Spectrum, Frequency Shifting, Ideal Low-pass Filter, Ideal High-pass Filter, Gaussian Frequency Filter, Butterworth Filter, Inverse Fourier Transform, DCT Basics

### Feature Detection and Matching

**Implemented (8):** Harris Corner Detection, Shi-Tomasi, FAST, SIFT, ORB, Brute Force Matching, FLANN Matching, RANSAC

**Planned (1):** Feature Descriptors

### Object Detection

**Implemented (7):** Sliding Window, Image Pyramids, HOG, Non-Maximum Suppression, Intersection over Union, Anchor Boxes, Bounding Box Regression

**Planned (3):** R-CNN Family, YOLO, SSD

### CNN and Deep Learning Fundamentals

**Implemented (13):** Perceptron, Neurons, Convolution, Feature Maps, Stride, Padding, Activation Functions, Pooling, Flatten, Fully Connected Layers, Softmax, Forward Propagation, Backpropagation Basics

**Planned (4):** Transfer Learning, VGG, ResNet, MobileNet

### Image Classification Experiments

**Planned (3):** Pretrained Classification, Architecture Comparison, Activation Inspection

### Video Processing and Object Tracking

**Planned (9):** Video Frame Extraction, Background Subtraction, Lucas-Kanade Optical Flow, Dense Optical Flow, Object Tracking, Kalman Filter, Centroid Tracking, SORT Fundamentals, Trajectory Visualization

### Image Stitching and Panorama

**Implemented (6):** Stitching Feature Detection, Stitching Feature Matching, Homography Estimation, Stitching Image Warping, Image Blending, Panorama Generation

These take a *second image* (upload or sample). With none chosen, a clearly labelled simulated pair is cut from your image so the true homography is known and the estimate can be scored.

### Stereo Vision and 3D Computer Vision

**Planned (11):** Stereo Camera Fundamentals, Camera Calibration, Intrinsic Parameters, Extrinsic Parameters, Epipolar Geometry, Stereo Rectification, Disparity Maps, Depth Estimation, Point Clouds, 3D Transformations, Projection Matrices

### Advanced Computer Vision

**Planned (16):** Vision Transformers, Image Patches, Patch Embeddings, Positional Embeddings, Self-Attention, Attention Maps, Semantic Segmentation, Instance Segmentation, Panoptic Segmentation, U-Net, Mask R-CNN, Grad-CAM, Class Activation Maps, Image Embeddings, Similarity Search, Contrastive Learning

## Why the rest is planned (not faked)

* **Pretrained deep-learning models** (classification, R-CNN family, YOLO, SSD, VGG, ResNet, MobileNet, transfer learning, ViT, segmentation networks, Grad-CAM, embeddings): need downloaded pretrained weights. Weight downloads could not be exercised in the development sandbox, so no such algorithm is offered rather than shipping something untested. PyTorch is installed and verified to run.
* **Video, optical flow, tracking**: need video input, which the app does not accept yet.
* **Stereo / calibration / 3-D**: need image pairs, calibration targets or depth data.

## What "implemented" means for each group

* **Computed from your image, verified against an independent reference where one exists.** Examples (each is asserted in the test-suite): morphology = OpenCV exactly (0 differing pixels, all 3 element shapes); Sobel/Scharr/Prewitt/Roberts/box/mean/sharpen/etc. pixel-inspector arithmetic equals the real output; Otsu threshold = OpenCV; histogram equalisation LUT = OpenCV; Harris response and Shi-Tomasi scores = OpenCV; own FAST segment test = OpenCV set exactly; HOG = scikit-image; NMS = `cv2.dnn.NMSBoxes`; template NCC = `cv2.matchTemplate`; geometric warps within ±1 grey level of OpenCV (OpenCV uses fixed-point arithmetic); homography (DLT/SVD) = `cv2.getPerspectiveTransform`; FFT/DFT/DCT round trips and shift theorem within 1e-8; backpropagation gradients = finite differences.
* **Wrapped OpenCV implementations (labelled as such in each lesson):** SIFT, ORB, CLAHE, k-means, watershed, FLANN, non-local-means, contour tracing. Their numbers are real, but the algorithm itself is not re-derived here.
* **Simulated inputs (labelled in the UI and in reports):** noise generators, denoising, deblurring, quality metrics, feature matching and RANSAC create a degraded/second view of your image with a fixed seed so results can be scored against a known truth.
* **Untrained networks (labelled):** CNN-basics demos use hand-designed filters or random seeded weights. The perceptron and backpropagation demos genuinely train, on pixels sampled from your image, and say what task they learn.

## Step-by-step view ("Watch it compute")

Every implemented algorithm page has a *Watch it compute* section with a Numbers / Image switch on the input and the output grid, a channel selector for colour images, and a region you move by clicking the main image or with the arrows. Three kinds:

* **Sliding window (24):** Mean Filter, Gaussian Blur, Median Filter, Bilateral Filter, Box Filter, Laplacian Filter, Sharpening Filter, Unsharp Masking, High-pass Filtering, Low-pass Filtering, Emboss Filter, Custom Convolution Kernel, Roberts Cross, Prewitt X and Y, Sobel X and Y, Scharr, Adaptive Thresholding, Erosion, Dilation, Morphological Gradient, Neurons, Convolution, Stride, Pooling. Play / Step / Back / Run all move the window one output position at a time; the calculation panel shows the real window numbers, kernel, products and result for that position.
* **Single pixel (8):** Binary Thresholding, Binary Inverse Thresholding, Truncation, To-Zero, Brightness Adjustment, Contrast Adjustment, Gamma Correction, Histogram Equalization. Each output number comes from the one input number at the same place.
* **Numbers only (88):** global, geometric, frequency, feature, detection and the remaining algorithms have no sliding-window story, so only the input/output numbers (with the switch) are shown. Nothing is animated that is not really happening.

Every step is recomputed independently of the algorithm's vectorised code and compared with the real output (`verified`); a mismatch is shown, never hidden.

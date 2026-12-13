const PHASES = [
  ['Foundation', true, 'Registry, secure upload, API, design system, workspace shell'],
  ['Gaussian Blur (reference algorithm)', true, 'Kernel, convolution, stages, mathematics, pixel inspector, animation, analysis'],
  ['Fundamentals, spatial filters, edges, segmentation, morphology', true, '65 algorithms with real stages, equations, pixel inspector and export (see the algorithm library for the exact list)'],
  ['Enhancement, geometry, frequency domain', true, 'Histogram methods, noise and restoration demos, warps and homography, FFT/DCT and frequency filters'],
  ['Features, detection building blocks, CNN basics', true, 'Harris, Shi-Tomasi, FAST, SIFT, ORB, matching and RANSAC (simulated second view), HOG, NMS, IoU, anchors, convolution/pooling/backprop demos'],
  ['Experiment Lab', true, 'Pipeline builder, multi-algorithm comparison and Gaussian parameter comparison'],
  ['Pretrained models, video, stereo / 3-D, stitching, transformers', false, 'Need pretrained weights, video input, image pairs or calibration data - listed in the library but marked planned'],
] as const

export default function Docs() {
  return (
    <article className="mx-auto max-w-[820px] px-5 py-12 [&_h2]:mt-12 [&_h2]:text-[30px] [&_p]:mt-3 [&_ul]:mt-3 [&_ul]:list-disc [&_ul]:space-y-1.5 [&_ul]:pl-6">
      <p className="eyebrow mb-2">Documentation</p>
      <h1 className="text-[44px]">How VisionLab keeps its promises</h1>
      <p className="mt-4 text-[18px] text-muted">VisionLab makes the inner working of vision algorithms visible. That only works if what you see is what was computed.</p>

      <h2 id="correctness">Scientific correctness</h2>
      <ul>
        <li>The uploaded image is the only source of numbers. Nothing on screen is a textbook example presented as your data.</li>
        <li>Outputs are produced by deterministic backend code. The browser draws what the server returns; it does not recompute images.</li>
        <li>Every stage is labelled: <em>computed image</em>, <em>computed numbers</em>, <em>computed for the selected pixel</em> or <em>conceptual step</em>. Conceptual steps never pretend to be arrays.</li>
        <li>The pixel inspector recomputes the weighted sum from the explicit neighbourhood and compares it with the real output pixel. The test-suite checks this for every pixel of test images, for gray and RGB, with several border modes.</li>
        <li>Where an algorithm needs a second view or a degraded copy (noise, denoising, deblurring, matching, RANSAC) the app builds it from your image with a fixed seed, says so in the workspace and the report, and scores the result against that known truth. Network demos that use fixed or random untrained weights say so too.</li>
        <li>Approximations are named (for example, the “bell inside window” percentage uses the error function).</li>
        <li>PSNR/SSIM are measured against the original image and are not quality scores for a deliberately blurred result.</li>
      </ul>

      <h2 id="architecture">Architecture</h2>
      <p>A FastAPI backend (Python 3.11) holds an <em>algorithm registry</em>. Each entry has metadata, an implementation class and educational copy kept in separate files. The React frontend reads the registry and renders the library, parameter controls and workspace from it. Adding an algorithm means adding a module that registers itself.</p>
      <ul>
        <li><strong>Upload safety:</strong> signature checks, size / pixel limits, re-encoding to clean PNG, random ids, temp-file cleanup after one hour.</li>
        <li><strong>Performance:</strong> results are cached by (image, normalised parameters); responses carry image URLs, not pixel arrays; the inspector computes one neighbourhood on demand; stale requests are cancelled and ignored.</li>
      </ul>

      <h2 id="status">What is implemented</h2>
      <ul className="!list-none !pl-0">
        {PHASES.map(([t, done, d]) => (
          <li key={t} className="flex gap-3"><span className={`tag mt-1 shrink-0 ${done ? 'tag-live' : 'tag-planned'}`}>{done ? 'done' : 'planned'}</span><span><strong>{t}.</strong> {d}</span></li>
        ))}
      </ul>

      <h2 id="troubleshooting">Troubleshooting</h2>
      <ul>
        <li><strong>“Cannot reach the VisionLab backend”</strong> - start it: <code className="mono">cd backend &amp;&amp; .venv/Scripts/python -m uvicorn app.main:app --reload</code></li>
        <li><strong>Git Bash opens a WSL prompt</strong> - call Git's own bash: <code className="mono">/usr/bin/bash scripts/setup.sh</code></li>
        <li><strong>Image rejected</strong> - use PNG, JPEG, BMP or WEBP up to 10 MB and 3 megapixels.</li>
      </ul>
    </article>
  )
}

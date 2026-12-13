import { ArrowRight } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { BeforeAfter } from '../components/image-viewer/BeforeAfter'
import { useCatalog } from '../hooks/useCatalog'
import { api } from '../services/api'
import type { ProcessResult } from '../types/api'

const FEATURED = [
  ['gaussian_blur', 'Gaussian Blur', 'Kernel generation, neighbourhood sums and the exact arithmetic behind each pixel.'],
  ['canny_edge_detection', 'Canny Edge Detection', 'Gradient, non-maximum suppression and hysteresis, stage by stage.'],
  ['binary_thresholding', 'Image Thresholding', 'Watch the histogram split into foreground and background.'],
  ['discrete_fourier_transform', 'Fourier Transform', 'An image as a sum of waves: spectrum, masks, reconstruction.'],
  ['feature_maps', 'CNN Feature Maps', 'What the layers of a network actually respond to.'],
]

export default function Landing() {
  const { algos, cats, error } = useCatalog()
  const [demo, setDemo] = useState<ProcessResult | null>(null)
  const [demoErr, setDemoErr] = useState(false)
  useEffect(() => {
    api.process('gaussian_blur', 'sample-astronaut', { kernel_size: 15, sigma_x: 3 }).then(setDemo).catch(() => setDemoErr(true))
  }, [])
  const status = (id: string) => algos.find((a) => a.id === id)?.status ?? 'planned'
  const live = algos.filter((a) => a.status === 'implemented').length

  return (
    <>
      <section className="mx-auto grid max-w-[1320px] gap-12 px-5 pb-20 pt-14 lg:grid-cols-[1.15fr_1fr] lg:pt-20">
        <div className="self-center">
          <p className="eyebrow mb-5">An interactive computer vision laboratory</p>
          <h1 className="text-[clamp(46px,7.4vw,92px)] leading-[0.98]">Every pixel<br />has a <em className="text-terracotta" style={{ fontVariationSettings: "'SOFT' 100, 'WONK' 1" }}>story.</em></h1>
          <p className="mt-7 max-w-xl text-[19px] leading-relaxed text-muted">
            Discover how computers see, process and understand images. Explore algorithms through real images, mathematical calculations and interactive experiments.
          </p>
          <div className="mt-9 flex flex-wrap gap-3">
            <Link to="/explore" className="btn btn-primary">Explore algorithms <ArrowRight size={16} aria-hidden /></Link>
            <Link to="/lab" className="btn btn-outline">Experiment Lab</Link>
          </div>
          <p className="mono mt-8 text-[12px] text-muted">{live ? `${live} algorithm${live > 1 ? 's' : ''} implemented · ${algos.length - live} on the roadmap` : error ? 'backend offline' : '…'}</p>
        </div>

        <div className="self-center">
          {demo ? (
            <>
              <BeforeAfter before={demo.images.input} after={demo.images.output} width={demo.input_metadata.width} height={demo.input_metadata.height}
                beforeLabel="Original" afterLabel="Gaussian blur" />
              <p className="mono mt-1 text-[12px] leading-relaxed text-muted">
                Real output: 15×15 kernel, σ = 3, computed by the backend in {demo.processing_time_ms.toFixed(1)} ms · mean abs. difference {demo.change_analysis.difference.mean_abs_difference.toFixed(2)} · SSIM {demo.change_analysis.difference.ssim.toFixed(3)}. Drag the line.
              </p>
            </>
          ) : (
            <div className="checker flex aspect-square items-center justify-center rounded-[3px] border border-rule p-8 text-center text-[14px] text-muted">
              {demoErr ? 'Start the VisionLab backend to see a live before/after here (see README).' : 'Computing a live example…'}
            </div>
          )}
        </div>
      </section>

      <section className="border-y border-rule bg-wash">
        <div className="mx-auto grid max-w-[1320px] gap-12 px-5 py-16 lg:grid-cols-[1fr_1.5fr]">
          <div>
            <p className="eyebrow mb-3">The library</p>
            <h2 className="text-[38px]">Sixteen areas of computer vision, from pixels to transformers.</h2>
            <p className="mt-4 max-w-md text-muted">Algorithms are added one at a time and only shown as ready once their output, stages and calculations come from a real implementation.</p>
            <Link to="/explore" className="link mt-5 inline-block">Browse the full library →</Link>
          </div>
          <ul className="grid gap-x-10 sm:grid-cols-2">
            {cats.map((c) => (
              <li key={c.id} className="border-t border-rule first:border-t-0 sm:[&:nth-child(2)]:border-t-0">
                <Link to={`/explore?cat=${c.id}`} className="group flex items-baseline gap-4 py-3">
                  <span className="mono w-5 text-[12px] text-muted">{c.letter}</span>
                  <span className="flex-1 font-display text-[18px] group-hover:text-terracotta">{c.name}</span>
                  <span className={`mono text-[11.5px] ${c.implemented ? 'text-[#55634a]' : 'text-muted'}`}>{c.implemented}/{c.count}</span>
                </Link>
              </li>
            ))}
            {error && <li className="text-[14px] text-muted">Start the backend to load the library.</li>}
          </ul>
        </div>
      </section>

      <section className="mx-auto max-w-[1320px] px-5 py-20">
        <p className="eyebrow mb-3">Featured experiments</p>
        <h2 className="mb-8 max-w-2xl text-[38px]">Pick any of these. Each one is implemented and computed from your image.</h2>
        <ul className="border-t border-charcoal">
          {FEATURED.map(([id, name, blurb], i) => {
            const ready = status(id) === 'implemented'
            const inner = (
              <div className={`grid items-baseline gap-4 border-b border-rule py-5 md:grid-cols-[3rem_1.1fr_2fr_auto] ${ready ? 'hover:bg-wash' : 'opacity-75'}`}>
                <span className="mono text-[12px] text-muted">{String(i + 1).padStart(2, '0')}</span>
                <span className="font-display text-[26px]">{name}</span>
                <span className="text-[15px] text-muted">{blurb}</span>
                <span className={`tag ${ready ? 'tag-live' : 'tag-planned'}`}>{ready ? 'ready · open →' : 'planned'}</span>
              </div>
            )
            return <li key={id}>{ready ? <Link to={`/algorithm/${id}`}>{inner}</Link> : inner}</li>
          })}
        </ul>
      </section>

      <section className="border-y border-rule">
        <div className="mx-auto grid max-w-[1320px] gap-0 px-5 md:grid-cols-2">
          <div className="py-14 md:pr-14">
            <p className="eyebrow mb-3">Learn mode</p>
            <h3 className="text-[32px]">For the first time you meet an idea.</h3>
            <p className="mt-3 text-muted">Plain-language explanations, guided one-click experiments, terminology and concept checks. Numbers stay folded away until you open them.</p>
          </div>
          <div className="border-t border-rule py-14 md:border-l md:border-t-0 md:pl-14">
            <p className="eyebrow mb-3">Experiment mode</p>
            <h3 className="text-[32px]">For when you want to poke at it.</h3>
            <p className="mt-3 text-muted">Every parameter, every intermediate result and calculation open at once. Upload your own image, export results, save configurations.</p>
          </div>
        </div>
        <p className="mx-auto max-w-[1320px] px-5 pb-8 text-[13px] text-muted">Both modes run exactly the same backend computation.</p>
      </section>

      <section className="mx-auto max-w-[1320px] px-5 py-20">
        <p className="eyebrow mb-3">How VisionLab works</p>
        <ol className="grid gap-8 md:grid-cols-4">
          {[['Select an algorithm', 'Pick from the library. Each has its own workspace.'], ['Upload an image', 'Or choose a sample. The pixels you provide drive every number.'],
            ['Explore its transformation', 'Compare, zoom, inspect stages and what changed.'], ['Understand its mathematics', 'Click any pixel and read the exact calculation behind it.']].map(([t, d], i) => (
            <li key={t} className="relative border-t-2 border-charcoal pt-4">
              <span className="mono text-[12px] text-terracotta">0{i + 1}</span>
              <h3 className="mt-1 text-[22px]">{t}</h3>
              <p className="mt-2 text-[14.5px] text-muted">{d}</p>
            </li>
          ))}
        </ol>
      </section>
    </>
  )
}

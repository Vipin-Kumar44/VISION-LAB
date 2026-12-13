import { Loader2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Banner, Section, Slider } from '../components/common/ui'
import { MultiCompare } from '../components/lab/MultiCompare'
import { PipelineBuilder } from '../components/lab/PipelineBuilder'
import { useCatalog } from '../hooks/useCatalog'
import { api, imageUrl } from '../services/api'
import type { ImageRecord, ProcessResult } from '../types/api'
import { fixed, ms } from '../utils/format'

const SIZES_DEFAULT = [3, 5, 7, 9]

/** Parameter comparison for Gaussian Blur: real backend runs, side by side. */
function ParameterComparison() {
  const [samples, setSamples] = useState<ImageRecord[]>([])
  const [imageId, setImageId] = useState('sample-astronaut')
  const [sigma, setSigma] = useState(1.5)
  const [sizes, setSizes] = useState(SIZES_DEFAULT)
  const [border, setBorder] = useState('reflect101')
  const [results, setResults] = useState<(ProcessResult | null)[]>([])
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => { api.samples().then(setSamples).catch((e) => setErr(e.message)) }, [])
  useEffect(() => {
    const ctrl = new AbortController()
    setBusy(true); setErr(null)
    const t = setTimeout(() => {
      Promise.all(sizes.map((k) => api.process('gaussian_blur', imageId, { kernel_size: k, sigma_x: sigma, link_sigma: true, border }, ctrl.signal)))
        .then((r) => { if (!ctrl.signal.aborted) { setResults(r); setBusy(false) } })
        .catch((e) => { if (e.name !== 'AbortError') { setErr(e.message); setBusy(false) } })
    }, 250)
    return () => { clearTimeout(t); ctrl.abort() }
  }, [imageId, sigma, sizes, border])

  return (
    <Section kicker="Available now" title="Parameter comparison · Gaussian Blur"
      aside={busy ? <span className="flex items-center gap-2 text-[13px] text-muted"><Loader2 size={14} className="animate-spin" aria-hidden />Computing…</span> : undefined}>
      <div className="mb-5 grid gap-5 md:grid-cols-4">
        <label className="text-[13px] font-semibold">Image
          <select value={imageId} onChange={(e) => setImageId(e.target.value)} className="mt-1 w-full rounded-[3px] border border-rule bg-paper px-2 py-1.5 text-[14px] font-normal">
            {samples.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
          </select></label>
        <div className="text-[13px] font-semibold">σ (shared) <span className="mono font-normal">{sigma}</span>
          <div className="mt-2"><Slider label="Sigma" value={sigma} min={0.5} max={6} step={0.1} onChange={(v) => setSigma(Math.round(v * 10) / 10)} /></div></div>
        <label className="text-[13px] font-semibold">Border
          <select value={border} onChange={(e) => setBorder(e.target.value)} className="mt-1 w-full rounded-[3px] border border-rule bg-paper px-2 py-1.5 text-[14px] font-normal">
            <option value="reflect101">Reflect 101</option><option value="replicate">Replicate</option><option value="constant">Constant zero</option><option value="wrap">Wrap</option><option value="reflect">Reflect</option></select></label>
        <fieldset className="text-[13px] font-semibold"><legend>Kernel sizes (odd, 3-31)</legend>
          <div className="mt-1 flex gap-1.5">{sizes.map((k, i) => (
            <input key={i} type="number" min={3} max={31} step={2} value={k} aria-label={`Kernel size ${i + 1}`} className="mono w-14 rounded-[3px] border border-rule bg-paper px-1.5 py-1 text-[13px] font-normal"
              onChange={(e) => { let v = Math.round(+e.target.value); if (v % 2 === 0) v += 1; v = Math.max(3, Math.min(31, v)); setSizes(sizes.map((s, j) => (j === i ? v : s))) }} />))}</div></fieldset>
      </div>
      {err && <Banner kind="error">{err}</Banner>}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {results.map((r, i) => r && (
          <figure key={i} className="card overflow-hidden">
            <img src={r.images.output} alt={`Gaussian blur ${r.kernel.size}×${r.kernel.size}`} className="aspect-square w-full object-cover" />
            <figcaption className="p-3">
              <p className="font-display text-[19px]">{r.kernel.size}×{r.kernel.size}</p>
              <dl className="mono mt-1 grid grid-cols-[auto_1fr] gap-x-3 text-[12px]">
                <dt className="text-muted">mean abs diff</dt><dd>{fixed(r.change_analysis.difference.mean_abs_difference, 3)}</dd>
                <dt className="text-muted">SSIM</dt><dd>{fixed(r.change_analysis.difference.ssim, 4)}</dd>
                <dt className="text-muted">bell in window</dt><dd>{(r.kernel.continuous_mass_inside_window_approx * 100).toFixed(1)}%</dd>
                <dt className="text-muted">time</dt><dd>{ms(r.processing_time_ms)}</dd>
              </dl>
            </figcaption>
          </figure>
        ))}
      </div>
      <div className="mt-4 flex items-center gap-3 text-[13px] text-muted"><img src={imageUrl(imageId)} alt="" className="h-10 w-10 rounded-[2px] object-cover" />
        Reference for all metrics: the original image. With σ fixed, larger windows only change the result while the window is smaller than about 3σ - after that the bell already fits and the extra weights are almost zero.</div>
    </Section>
  )
}

export default function Lab() {
  const { algos, cats, loading, error } = useCatalog()
  return (
    <div className="mx-auto max-w-[1320px] space-y-8 px-5 py-12">
      <header><p className="eyebrow mb-2">Experiment Lab</p><h1 className="text-[44px]">Compare, vary, combine.</h1>
        <p className="mt-3 max-w-2xl text-muted">The lab uses the same backend computation as every algorithm workspace: nothing here is mocked. Pipelines pass each step's real output to the next one and report any automatic conversion.</p></header>
      {error && <Banner kind="error">{error}</Banner>}
      {loading && <p className="text-muted">Loading algorithms…</p>}
      {!loading && !error && <PipelineBuilder algos={algos} cats={cats} />}
      {!loading && !error && <MultiCompare algos={algos} cats={cats} />}
      <ParameterComparison />
    </div>
  )
}

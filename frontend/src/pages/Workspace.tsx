import { ChevronRight, Loader2 } from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { ExportPanel } from '../components/algorithm-workspace/ExportPanel'
import { ImageSource } from '../components/algorithm-workspace/ImageSource'
import { IntroPanel } from '../components/algorithm-workspace/IntroPanel'
import { ParameterPanel } from '../components/algorithm-workspace/ParameterPanel'
import { PixelInspector } from '../components/algorithm-workspace/PixelInspector'
import { StageExplorer } from '../components/algorithm-workspace/StageExplorer'
import { Banner, Disclosure, Section, Segmented } from '../components/common/ui'
import { StepView } from '../components/generic/StepView'
import { ZoomPair } from '../components/image-viewer/ZoomPair'
import { Equation } from '../components/mathematics/Equation'
import { HistogramChart } from '../components/visualizations/HistogramChart'
import { KernelView } from '../components/visualizations/KernelView'
import { StatsPanel } from '../components/visualizations/StatsPanel'
import { api } from '../services/api'
import { getExperiment } from '../services/savedExperiments'
import { useWorkspace, type Mode } from '../stores/workspace'
import { cn } from '../utils/cn'
import { useCatalog } from '../hooks/useCatalog'
import type { AlgorithmMeta } from '../types/api'

/** Learn mode folds heavy numeric sections behind disclosures; Experiment mode shows everything. */
function Panel({ mode, heavy, id, kicker, title, children }: { mode: Mode; heavy?: boolean; id: string; kicker: string; title: string; children: ReactNode }) {
  if (mode === 'learn' && heavy) return <Disclosure key={mode} id={id} kicker={kicker} title={title}>{children}</Disclosure>
  return <Section id={id} kicker={kicker} title={title}>{children}</Section>
}

const TOC = [['intro', 'Introduction'], ['output', 'Output'], ['steps', 'Step by step'], ['changes', 'What changed'], ['stages', 'Stages'], ['math', 'Mathematics'], ['inspector', 'Pixel inspector'], ['export', 'Export']]

export default function Workspace() {
  const { id = '' } = useParams()
  const [sp] = useSearchParams()
  const { cats } = useCatalog()
  const [loadErr, setLoadErr] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [right, setRight] = useState<'output' | 'difference'>('output')
  const s = useWorkspace()
  const { algo, mode, image, params, result, status, error, selected, inspect, inspectError } = s

  useEffect(() => {
    let alive = true
    setLoadErr(null); setNotice(null)
    ;(async () => {
      try {
        const meta: AlgorithmMeta = await api.algorithm(id)
        if (!alive) return
        if (meta.status !== 'implemented') { setLoadErr(`${meta.name} is planned and has no workspace yet.`); return }
        const exp = sp.get('exp') ? await getExperiment(sp.get('exp')!) : undefined
        useWorkspace.getState().init(meta, exp?.params)
        if (exp && exp.imageRef.kind === 'upload') setNotice(`"${exp.name}" was made with an uploaded image (${exp.imageRef.name}). Uploads are temporary, so pick or upload an image to apply its saved parameters.`)
        const start = sp.get('image') ?? (exp?.imageRef.kind === 'sample' ? exp.imageRef.id : exp ? null : 'sample-astronaut')
        if (start) { try { const rec = await api.imageInfo(start); if (alive) useWorkspace.getState().setImage(rec) } catch { /* samples unavailable: user can upload */ } }
      } catch (e) { if (alive) setLoadErr((e as Error).message) }
    })()
    return () => { alive = false }
  }, [id, sp])

  if (loadErr) return <div className="mx-auto max-w-3xl px-5 py-20"><Banner kind="error">{loadErr}</Banner><p className="mt-4"><Link className="link" to="/explore">← Back to the algorithm library</Link></p></div>
  if (!algo) return <div className="mx-auto flex max-w-3xl items-center gap-3 px-5 py-20 text-muted"><Loader2 className="animate-spin" size={18} aria-hidden /> Loading workspace…</div>

  const cat = cats.find((c) => c.id === algo.category_id)
  const eq = result?.mathematical_data.equations
  const mass = result?.kernel.continuous_mass_inside_window_approx

  return (
    <div className="mx-auto max-w-[1320px] overflow-x-clip px-5 pb-10 pt-8">
      <nav aria-label="Breadcrumb" className="mono mb-3 flex items-center gap-1.5 text-[12px] text-muted">
        <Link className="hover:text-charcoal" to="/explore">Algorithms</Link><ChevronRight size={12} aria-hidden />
        <span>{cat?.name ?? algo.category_id}</span><ChevronRight size={12} aria-hidden /><span className="text-charcoal">{algo.name}</span>
      </nav>
      <header className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-[40px] sm:text-[48px]">{algo.name}</h1>
          <p className="mt-1 flex flex-wrap items-center gap-2"><span className="tag">{algo.difficulty}</span><span className="tag tag-live">implemented</span>
            <span className="mono text-[12.5px] text-muted">{algo.math_concept}</span></p>
        </div>
        <div className="flex flex-col items-start gap-1 sm:items-end">
          <Segmented label="Mode" value={mode} onChange={s.setMode}
            options={[{ value: 'learn', label: 'Learn', title: 'Guided, progressive disclosure' }, { value: 'experiment', label: 'Experiment', title: 'Everything visible, export and save' }]} />
          <p className="text-[12px] text-muted">{mode === 'learn' ? 'Guided: numbers are folded away until you open them.' : 'Everything open · same computation as Learn mode.'}</p>
        </div>
      </header>

      <nav aria-label="On this page" className="mb-6 flex gap-4 overflow-x-auto border-b border-rule pb-2 text-[13px]">
        {TOC.map(([h, l]) => <a key={h} href={`#${h}`} className="shrink-0 text-muted hover:text-charcoal">{l}</a>)}
      </nav>
      {notice && <div className="mb-4"><Banner kind="warn">{notice}</Banner></div>}

      <div className="grid gap-6 lg:grid-cols-[340px_minmax(0,1fr)]">
        <aside className="space-y-6">
          <Section id="input" kicker="Step 1" title="Input image"><ImageSource image={image} onPick={s.setImage} /></Section>
          {/* Parameters stay in view while the long results column scrolls */}
          <div className="lg:sticky lg:top-20">
            <Section id="params" kicker="Step 2" title="Parameters">
              <ParameterPanel defs={algo.params} params={params} onChange={s.setParams} />
              {mass !== undefined && mass < 0.99 && <div className="mt-4"><Banner kind="warn">The window truncates the bell (≈{(mass * 100).toFixed(1)}% of a full Gaussian fits).</Banner></div>}
            </Section>
          </div>
        </aside>

        <div className="min-w-0 space-y-6">
          <Section id="intro" kicker="Step 0" title="Understand the algorithm"><IntroPanel algo={algo} mode={mode} equation={eq?.gaussian} onTry={(p) => s.setParams(p, true)} /></Section>

          <Section id="output" kicker="Step 3" title="Original and processed image"
            aside={<Segmented label="Right panel" value={right} onChange={setRight} options={[{ value: 'output', label: 'Output' }, { value: 'difference', label: 'Difference' }]} />}>
            {status === 'loading' && <p className="mb-2 flex items-center gap-2 text-[13px] text-muted" role="status"><Loader2 size={14} className="animate-spin" aria-hidden /> Processing on the backend…</p>}
            {error && <div className="mb-3"><Banner kind="error">{error}</Banner></div>}
            {!image && <Banner kind="note">Pick a sample or upload an image to begin.</Banner>}
            {result && (
              <div className={cn('transition-opacity', status === 'loading' && 'opacity-60')}>
                <ZoomPair width={result.input_metadata.width} height={result.input_metadata.height}
                  leftUrl={result.images.input} rightUrl={result.images[right]}
                  leftLabel="Original" rightLabel={right === 'output' ? `Gaussian blur · ${result.kernel.size}×${result.kernel.size}, σ=${result.kernel.sigma_x}${result.kernel.sigma_x !== result.kernel.sigma_y ? `/${result.kernel.sigma_y}` : ''}` : `Difference ×${result.change_analysis.difference.difference_gain.toFixed(1)}`}
                  selected={selected} onSelect={s.select} radius={result.kernel.radius} />
                <p className="mt-3 text-[13px] text-muted">
                  Click a pixel (or focus a panel and use the arrow keys) to choose it - the dashed box is its {result.kernel.size}×{result.kernel.size} neighbourhood.
                  {right === 'difference' && ` Difference = largest per-channel |original − output|, multiplied by ${result.change_analysis.difference.difference_gain.toFixed(2)} so the strongest change is white.`}
                </p>
              </div>
            )}
          </Section>

          {result && (
            <>
              {image && (
                <Section id="steps" kicker="Numbers" title="Watch the convolution, step by step">
                  <StepView algo={algo} imageId={image.id} params={params} selected={selected} onSelect={s.select}
                    inSize={{ width: result.input_metadata.width, height: result.input_metadata.height }}
                    outSize={{ width: result.output_metadata.width, height: result.output_metadata.height }} />
                </Section>
              )}

              <Section id="changes" kicker="Step 4" title="What changed in your image?">
                <StatsPanel a={result.change_analysis} timeMs={result.processing_time_ms} compact={mode === 'learn'} />
                <div className="mt-6">
                  {mode === 'learn' ? (
                    <Disclosure key={mode} title="Histogram comparison"><HistogramChart input={result.change_analysis.histogram_input} output={result.change_analysis.histogram_output} channels={result.input_metadata.channel_names} /></Disclosure>
                  ) : (
                    <><h3 className="mb-2 font-display text-[20px]">Histogram comparison</h3><HistogramChart input={result.change_analysis.histogram_input} output={result.change_analysis.histogram_output} channels={result.input_metadata.channel_names} /></>
                  )}
                </div>
              </Section>

              <Section id="stages" kicker="Step 5" title="Intermediate processing stages">
                <StageExplorer result={result} inspect={inspect} selected={selected} />
              </Section>

              <Panel mode={mode} heavy id="math" kicker="Step 6" title="Mathematical calculations">
                <div className="space-y-6">
                  <div className="grid gap-x-8 gap-y-1 md:grid-cols-2">
                    {([['gaussian', '1 · Gaussian function'], ['normalise', '2 · Normalisation'], ['convolution', '3 · Weighted sum'], ['output', '4 · Rounding and clipping']] as const).map(([k, t]) => (
                      <div key={k}><p className="eyebrow">{t}</p><Equation tex={result.mathematical_data.equations[k]} /></div>
                    ))}
                  </div>
                  <div>
                    <p className="eyebrow mb-2">Your kernel, generated from the formula above</p>
                    <KernelView kernel={result.kernel} />
                  </div>
                  <dl className="mono grid gap-x-8 gap-y-1 text-[12.5px] sm:grid-cols-2">
                    <div><dt className="inline text-muted">border mode: </dt><dd className="inline">{String(result.mathematical_data.values.border_label)}</dd></div>
                    <div><dt className="inline text-muted">compute dtype: </dt><dd className="inline">{String(result.mathematical_data.arithmetic.compute_dtype)} → {String(result.mathematical_data.arithmetic.output_dtype)}</dd></div>
                    <div><dt className="inline text-muted">rounding: </dt><dd className="inline">{String(result.mathematical_data.arithmetic.rounding)}</dd></div>
                    <div><dt className="inline text-muted">values clipped: </dt><dd className="inline">{String(result.mathematical_data.arithmetic.clipped_values)}</dd></div>
                  </dl>
                  <Banner kind="note"><strong>Border handling.</strong> {String(result.mathematical_data.values.border_description)} <strong>Locality.</strong> {result.mathematical_data.locality} <strong>Implementation.</strong> {String(result.mathematical_data.arithmetic.implementation_note)}</Banner>
                </div>
              </Panel>

              <Panel mode={mode} heavy id="inspector" kicker="Step 7" title="Pixel inspector">
                {inspectError && <Banner kind="error">{inspectError}</Banner>}
                {inspect ? <PixelInspector data={inspect} equation={eq?.convolution} /> : <Banner kind="note">Click a pixel in the images above to inspect its calculation.</Banner>}
              </Panel>

              <Panel mode={mode} id="export" kicker="Step 8" title="Metrics and export">
                <ExportPanel algo={algo} result={result} inspect={inspect} />
              </Panel>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

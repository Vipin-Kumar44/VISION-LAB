import { ChevronRight, Loader2 } from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { ImageSource } from '../components/algorithm-workspace/ImageSource'
import { ParameterPanel } from '../components/algorithm-workspace/ParameterPanel'
import { Banner, Disclosure, Section, Segmented } from '../components/common/ui'
import { GenericChanges } from '../components/generic/GenericChanges'
import { GenericExport } from '../components/generic/GenericExport'
import { GenericInspector } from '../components/generic/GenericInspector'
import { GenericStages } from '../components/generic/GenericStages'
import { StepView } from '../components/generic/StepView'
import { showValue, prettyKey } from '../components/generic/formatCell'
import { ZoomPair } from '../components/image-viewer/ZoomPair'
import { Equation } from '../components/mathematics/Equation'
import { useCatalog } from '../hooks/useCatalog'
import { api } from '../services/api'
import { getExperiment } from '../services/savedExperiments'
import { useGeneric } from '../stores/generic'
import type { Mode } from '../stores/workspace'
import type { AlgorithmMeta, GenericResult } from '../types/api'
import { cn } from '../utils/cn'

function Panel({ mode, heavy, id, kicker, title, children }: { mode: Mode; heavy?: boolean; id: string; kicker: string; title: string; children: ReactNode }) {
  if (mode === 'learn' && heavy) return <Disclosure key={mode} id={id} kicker={kicker} title={title}>{children}</Disclosure>
  return <Section id={id} kicker={kicker} title={title}>{children}</Section>
}

const TOC = [['intro', 'Introduction'], ['output', 'Output'], ['steps', 'Step by step'], ['changes', 'What changed'], ['stages', 'Stages'], ['math', 'Mathematics'], ['inspector', 'Pixel inspector'], ['export', 'Export']]

function Intro({ algo, mode }: { algo: AlgorithmMeta; mode: Mode }) {
  const c = algo.content
  return (
    <div className="grid gap-8 lg:grid-cols-[1.35fr_1fr]">
      <div className="space-y-4 text-[16px]">
        {c.tagline && <p className="font-display text-[22px] italic leading-snug text-terracotta">{c.tagline}</p>}
        {c.what && <p><strong>What it does.</strong> {c.what}</p>}
        {!!c.how?.length && (
          <div><p className="mb-1 font-semibold">How it works</p>
            <ol className="list-decimal space-y-1 pl-5 marker:font-mono marker:text-muted">{c.how.map((h) => <li key={h}>{h}</li>)}</ol></div>
        )}
        {(mode === 'experiment' || !!c.limitations) && !!c.limitations && <p className="text-muted"><strong>Limitation.</strong> {c.limitations}</p>}
        {!!(c as { simulated?: string }).simulated && <Banner kind="warn"><strong>Simulation.</strong> {(c as { simulated?: string }).simulated}</Banner>}
      </div>
      <aside className="space-y-4 border-l border-rule pl-0 lg:pl-8">
        <div><p className="eyebrow mb-1">Mathematical foundation</p><p className="mono text-[14px]">{algo.math_concept || '-'}</p></div>
        <div><p className="eyebrow mb-1">Where it is used</p>
          <ul className="list-disc space-y-0.5 pl-5 text-[14.5px]">{algo.applications.map((a) => <li key={a}>{a}</li>)}</ul></div>
        <dl className="mono grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-[12.5px]">
          <dt className="text-muted">input</dt><dd>{algo.input_types.join(', ')}</dd>
          <dt className="text-muted">difficulty</dt><dd>{algo.difficulty}</dd>
          <dt className="text-muted">parameters</dt><dd>{algo.params.length ? algo.params.map((p) => p.label).join(', ') : 'none'}</dd>
        </dl>
      </aside>
    </div>
  )
}

function Values({ values }: { values: Record<string, unknown> }) {
  const entries = Object.entries(values)
  if (!entries.length) return null
  return (
    <dl className="mono grid gap-x-8 gap-y-1 text-[12.5px] md:grid-cols-2">
      {entries.map(([k, v]) => <div key={k} className="min-w-0"><dt className="inline text-muted">{prettyKey(k)}: </dt><dd className="inline break-words">{showValue(v)}</dd></div>)}
    </dl>
  )
}

function OutputPair({ result, right, selected, onSelect }: { result: GenericResult; right: 'output' | 'difference'; selected: { x: number; y: number } | null; onSelect: (x: number, y: number) => void }) {
  const im = result.input_metadata, om = result.output_metadata
  const same = im.width === om.width && im.height === om.height
  const hasDiff = !!result.images.difference
  if (!same || (right === 'difference' && !hasDiff)) {
    return (
      <div className="grid gap-4 sm:grid-cols-2">
        {[['Original', result.images.input, im.width, im.height], ['Output', result.images.output, om.width, om.height]].map(([t, u, w, h]) => (
          <figure key={String(t)} className="rounded-[3px] border border-rule bg-wash p-2">
            <img src={String(u)} alt={`${t} image, ${w} by ${h}`} className="mx-auto max-h-[420px] max-w-full object-contain" style={Number(w) < 80 ? { imageRendering: 'pixelated' } : undefined} />
            <figcaption className="mono mt-1 text-center text-[12px] text-muted">{t} · {w}×{h}</figcaption>
          </figure>
        ))}
        {!same && <p className="col-span-full text-[13px] text-muted">The output has a different size from the input, so the two are shown separately (not zoom-synchronised).</p>}
      </div>
    )
  }
  return (
    <ZoomPair width={im.width} height={im.height} leftUrl={result.images.input} rightUrl={result.images[right]} leftLabel="Original"
      rightLabel={right === 'output' ? 'Output' : `Difference ×${result.change_analysis.difference?.difference_gain.toFixed(1)}`} selected={selected} onSelect={onSelect} radius={0} />
  )
}

export default function GenericWorkspace({ meta }: { meta: AlgorithmMeta }) {
  const [sp] = useSearchParams()
  const { cats } = useCatalog()
  const [notice, setNotice] = useState<string | null>(null)
  const [right, setRight] = useState<'output' | 'difference'>('output')
  const s = useGeneric()
  const { algo, mode, image, params, result, status, error, selected, inspect, inspectError, stage } = s

  useEffect(() => {
    let alive = true
    setNotice(null)
    ;(async () => {
      const exp = sp.get('exp') ? await getExperiment(sp.get('exp')!) : undefined
      if (!alive) return
      useGeneric.getState().init(meta, exp?.params)
      if (exp && exp.imageRef.kind === 'upload') setNotice(`"${exp.name}" was made with an uploaded image (${exp.imageRef.name}). Uploads are temporary, so pick or upload an image to apply its saved parameters.`)
      const start = sp.get('image') ?? (exp?.imageRef.kind === 'sample' ? exp.imageRef.id : exp ? null : 'sample-astronaut')
      if (start) { try { const rec = await api.imageInfo(start); if (alive) useGeneric.getState().setImage(rec) } catch { /* samples unavailable: user can upload */ } }
    })()
    return () => { alive = false }
  }, [meta, sp])

  if (!algo || algo.id !== meta.id) return <div className="mx-auto flex max-w-3xl items-center gap-3 px-5 py-20 text-muted"><Loader2 className="animate-spin" size={18} aria-hidden /> Loading workspace…</div>
  const cat = cats.find((c) => c.id === algo.category_id)
  const hasDiff = !!result?.images.difference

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
            {result?.mathematical_data.simulated && <span className="tag tag-planned" title={result.mathematical_data.simulated}>uses a simulated input</span>}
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
          <div className="lg:sticky lg:top-20">
            <Section id="params" kicker="Step 2" title="Parameters">
              {algo.params.length ? <ParameterPanel defs={algo.params} params={params} onChange={s.setParams} /> : <p className="text-[14px] text-muted">This algorithm has no adjustable parameters.</p>}
            </Section>
          </div>
        </aside>

        <div className="min-w-0 space-y-6">
          <Section id="intro" kicker="Step 0" title="Understand the algorithm"><Intro algo={algo} mode={mode} /></Section>

          <Section id="output" kicker="Step 3" title="Original and processed image"
            aside={hasDiff ? <Segmented label="Right panel" value={right} onChange={setRight} options={[{ value: 'output', label: 'Output' }, { value: 'difference', label: 'Difference' }]} /> : undefined}>
            {status === 'loading' && <p className="mb-2 flex items-center gap-2 text-[13px] text-muted" role="status"><Loader2 size={14} className="animate-spin" aria-hidden /> Processing on the backend…</p>}
            {error && <div className="mb-3"><Banner kind="error">{error}</Banner></div>}
            {!image && <Banner kind="note">Pick a sample or upload an image to begin.</Banner>}
            {result?.notices.map((n) => <div key={n} className="mb-3"><Banner kind="warn">{n}</Banner></div>)}
            {result && (
              <div className={cn('transition-opacity', status === 'loading' && 'opacity-60')}>
                <OutputPair result={result} right={right} selected={selected} onSelect={s.select} />
                <p className="mt-3 text-[13px] text-muted">Click a pixel (or focus a panel and use the arrow keys) to inspect it, or see its <a className="link" href="#steps">numbers and the step-by-step calculation</a>.
                  {right === 'difference' && ' Difference = largest per-channel |original − output|, scaled so the strongest change is white.'}</p>
              </div>
            )}
          </Section>

          {result && image && (
            <Section id="steps" kicker="Numbers" title="Watch it compute, step by step">
              <StepView algo={algo} imageId={image.id} params={params} selected={selected} onSelect={s.select}
                inSize={{ width: result.input_metadata.width, height: result.input_metadata.height }}
                outSize={{ width: result.output_metadata.width, height: result.output_metadata.height }} />
            </Section>
          )}

          {result && (
            <>
              <Section id="changes" kicker="Step 4" title="What changed in your image?"><GenericChanges result={result} compact={mode === 'learn'} /></Section>
              <Section id="stages" kicker="Step 5" title="Intermediate processing stages"><GenericStages result={result} index={stage} onIndex={s.setStage} /></Section>

              <Panel mode={mode} heavy id="math" kicker="Step 6" title="Mathematical calculations">
                <div className="space-y-6">
                  <div className="grid gap-x-8 gap-y-3 md:grid-cols-2">
                    {result.mathematical_data.equations.map((e) => <div key={e.title}><p className="eyebrow">{e.title}</p><Equation tex={e.tex} /></div>)}
                  </div>
                  <div><p className="eyebrow mb-2">Values computed from your image</p><Values values={result.mathematical_data.values} /></div>
                  <Banner kind="note"><strong>Locality.</strong> {result.mathematical_data.locality}</Banner>
                  {result.mathematical_data.simulated && <Banner kind="warn"><strong>Simulation.</strong> {result.mathematical_data.simulated}</Banner>}
                </div>
              </Panel>

              <Panel mode={mode} heavy id="inspector" kicker="Step 7" title="Pixel inspector">
                {inspectError && <Banner kind="error">{inspectError}</Banner>}
                {inspect ? <GenericInspector data={inspect} /> : <Banner kind="note">Click a pixel in the images above to inspect its calculation.</Banner>}
              </Panel>

              <Panel mode={mode} id="export" kicker="Step 8" title="Metrics and export"><GenericExport algo={algo} result={result} inspect={inspect} /></Panel>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

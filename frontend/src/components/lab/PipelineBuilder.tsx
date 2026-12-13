import { ArrowDown, ArrowUp, Loader2, Play, Plus, Save, Trash2 } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../../services/api'
import { deletePipeline, listPipelines, savePipeline, type SavedPipeline } from '../../services/pipelines'
import { defaultParams } from '../../stores/workspace'
import type { AlgorithmMeta, Category, ImageRecord, Params, PipelineResult } from '../../types/api'
import { fixed, ms } from '../../utils/format'
import { ImageSource } from '../algorithm-workspace/ImageSource'
import { ParameterPanel } from '../algorithm-workspace/ParameterPanel'
import { Banner, Section } from '../common/ui'
import { showValue } from '../generic/formatCell'
import { AlgorithmSelect } from './AlgorithmSelect'

interface Node { key: string; algorithm: string; params: Params }
const uid = () => Math.random().toString(36).slice(2, 9)
const PRESET: { name: string; steps: string[] }[] = [
  { name: 'Edges: Gaussian → Canny → Dilation', steps: ['gaussian_blur', 'canny_edge_detection', 'dilation'] },
  { name: 'Clean mask: Otsu → Opening → Closing', steps: ['otsu_thresholding', 'opening', 'closing'] },
  { name: 'Enhance: CLAHE → Unsharp masking', steps: ['clahe', 'unsharp_masking'] },
]

export function PipelineBuilder({ algos, cats }: { algos: AlgorithmMeta[]; cats: Category[] }) {
  const impl = useMemo(() => algos.filter((a) => a.status === 'implemented'), [algos])
  const byId = useMemo(() => new Map(algos.map((a) => [a.id, a])), [algos])
  const [image, setImage] = useState<ImageRecord | null>(null)
  const [nodes, setNodes] = useState<Node[]>([])
  const [pick, setPick] = useState('gaussian_blur')
  const [open, setOpen] = useState<string | null>(null)
  const [res, setRes] = useState<PipelineResult | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [saved, setSaved] = useState<SavedPipeline[]>([])
  const [name, setName] = useState('My pipeline')
  const seq = useRef(0)

  const refresh = () => listPipelines().then(setSaved).catch(() => setSaved([]))
  useEffect(() => { void refresh() }, [])
  useEffect(() => { api.imageInfo('sample-astronaut').then(setImage).catch(() => undefined) }, [])

  const mk = (algorithm: string, params?: Params): Node => ({ key: uid(), algorithm, params: { ...defaultParams(byId.get(algorithm)!), ...(params ?? {}) } })
  const nodesKey = JSON.stringify(nodes.map((n) => [n.algorithm, n.params]))

  // Re-run (debounced, cancellable) whenever the image or any step changes.
  useEffect(() => {
    if (!image || !nodes.length) { setRes(null); setErr(null); return }
    const ctrl = new AbortController(); const mine = ++seq.current
    setBusy(true)
    const t = setTimeout(() => {
      api.runPipeline(image.id, nodes.map((n) => ({ algorithm: n.algorithm, params: n.params })), ctrl.signal)
        .then((r) => { if (mine === seq.current) { setRes(r); setErr(null); setBusy(false) } })
        .catch((e: Error) => { if (e.name !== 'AbortError' && mine === seq.current) { setErr(e.message); setBusy(false) } })
    }, 350)
    return () => { clearTimeout(t); ctrl.abort() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [image?.id, nodesKey])

  const move = (i: number, d: -1 | 1) => setNodes((ns) => { const a = [...ns]; const j = i + d; if (j < 0 || j >= a.length) return ns; [a[i], a[j]] = [a[j], a[i]]; return a })

  return (
    <Section kicker="Pipeline builder" title="Chain algorithms - every step gets the previous step's output">
      <div className="grid gap-6 lg:grid-cols-[320px_minmax(0,1fr)]">
        <div className="space-y-5">
          <ImageSource image={image} onPick={setImage} />
          <div className="space-y-2">
            <label htmlFor="pipe-add" className="text-[13px] font-semibold">Add a step</label>
            <AlgorithmSelect id="pipe-add" algos={impl} cats={cats} value={pick} onChange={setPick} label="Algorithm to add" />
            <button className="btn btn-outline btn-sm" disabled={nodes.length >= 8 || !byId.get(pick)} onClick={() => setNodes([...nodes, mk(pick)])}><Plus size={14} aria-hidden /> Add step {nodes.length >= 8 && '(max 8)'}</button>
          </div>
          <div>
            <p className="mb-1 text-[13px] font-semibold">Start from an example</p>
            <ul className="space-y-1">{PRESET.map((p) => (
              <li key={p.name}><button className="text-left text-[13.5px] text-terracotta underline-offset-2 hover:underline" disabled={!p.steps.every((s) => byId.has(s))}
                onClick={() => setNodes(p.steps.map((s) => mk(s)))}>{p.name}</button></li>))}</ul>
          </div>
          <div className="space-y-2 border-t border-rule pt-4">
            <p className="text-[13px] font-semibold">Saved pipelines (this browser)</p>
            <div className="flex gap-2"><input aria-label="Pipeline name" value={name} onChange={(e) => setName(e.target.value)} maxLength={60} className="w-full rounded-[3px] border border-rule bg-paper px-2 py-1 text-[13.5px]" />
              <button className="btn btn-outline btn-sm" disabled={!nodes.length} onClick={async () => { await savePipeline({ id: crypto.randomUUID(), name: name.trim() || 'Pipeline', steps: nodes.map((n) => ({ algorithm: n.algorithm, params: n.params })), createdAt: new Date().toISOString() }); void refresh() }}><Save size={14} aria-hidden /> Save</button></div>
            {saved.length === 0 && <p className="text-[12.5px] text-muted">None yet.</p>}
            <ul className="space-y-1">{saved.map((p) => (
              <li key={p.id} className="flex items-center justify-between gap-2 text-[13.5px]">
                <button className="text-left hover:underline" onClick={() => setNodes(p.steps.filter((s) => byId.has(s.algorithm)).map((s) => mk(s.algorithm, s.params)))}>{p.name} <span className="text-muted">· {p.steps.length} steps</span></button>
                <button aria-label={`Delete pipeline ${p.name}`} className="btn btn-quiet btn-sm" onClick={async () => { await deletePipeline(p.id); void refresh() }}><Trash2 size={13} aria-hidden /></button></li>))}</ul>
          </div>
        </div>

        <div className="min-w-0 space-y-4">
          {nodes.length === 0 && <Banner kind="note">Add a step, or start from an example. The result of each step is computed by the backend and passed on unchanged - including any overlays an algorithm draws.</Banner>}
          {err && <Banner kind="error">{err}</Banner>}
          {busy && <p className="flex items-center gap-2 text-[13px] text-muted" role="status"><Loader2 size={14} className="animate-spin" aria-hidden /> Running the pipeline on the backend…</p>}
          <ol className="space-y-4">
            {res && image && (
              <li className="card p-3"><div className="flex items-center gap-4"><img src={res.input.url} alt="Pipeline input" className="h-28 w-28 rounded-[2px] object-cover" />
                <div><p className="eyebrow">Input</p><p className="font-display text-[20px]">{res.input.name}</p><p className="mono text-[12px] text-muted">{res.input.width}×{res.input.height}</p></div></div></li>
            )}
            {nodes.map((n, i) => {
              const a = byId.get(n.algorithm)!; const r = res?.steps[i]; const openNode = open === n.key
              return (
                <li key={n.key} className="card p-3">
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <p className="font-display text-[20px]"><span className="mono mr-2 text-[13px] text-muted">{i + 1}</span>{a.name}</p>
                    <div className="flex gap-1" role="group" aria-label={`Step ${i + 1} actions`}>
                      <button className="btn btn-quiet btn-sm" onClick={() => setOpen(openNode ? null : n.key)} aria-expanded={openNode}>Parameters</button>
                      <button className="btn btn-quiet btn-sm" aria-label="Move step up" disabled={i === 0} onClick={() => move(i, -1)}><ArrowUp size={14} aria-hidden /></button>
                      <button className="btn btn-quiet btn-sm" aria-label="Move step down" disabled={i === nodes.length - 1} onClick={() => move(i, 1)}><ArrowDown size={14} aria-hidden /></button>
                      <button className="btn btn-quiet btn-sm" aria-label="Remove step" onClick={() => setNodes(nodes.filter((x) => x.key !== n.key))}><Trash2 size={14} aria-hidden /></button>
                    </div>
                  </div>
                  {openNode && <div className="mb-3 rounded-[3px] border border-rule bg-ivory p-3"><ParameterPanel defs={a.params} params={n.params} onChange={(patch) => setNodes((ns) => ns.map((x) => (x.key === n.key ? { ...x, params: { ...x.params, ...patch } } : x)))} />
                    {a.params.length === 0 && <p className="text-[13px] text-muted">No parameters.</p>}</div>}
                  {r ? (
                    <div className="grid gap-3 sm:grid-cols-[minmax(0,240px)_1fr]">
                      <img src={r.output_url} alt={`Output of step ${i + 1}: ${a.name}`} className="max-h-60 w-full rounded-[2px] border border-rule bg-wash object-contain" style={r.output_size[0] < 80 ? { imageRendering: 'pixelated' } : undefined} />
                      <div className="space-y-2 text-[13.5px]">
                        <p className="mono text-[12px] text-muted">{r.input_size[0]}×{r.input_size[1]}×{r.input_channels} → {r.output_size[0]}×{r.output_size[1]}×{r.output_channels} · {r.processing_time_ms === null ? '' : ms(r.processing_time_ms)}
                          {r.mean_abs_change_vs_input !== null && <> · mean |change| vs its input {fixed(r.mean_abs_change_vs_input, 2)}</>}</p>
                        {r.notices.map((x) => <Banner key={x} kind="warn">{x}</Banner>)}
                        {r.simulated && <Banner kind="warn"><strong>Simulation.</strong> {r.simulated}</Banner>}
                        <dl className="mono grid gap-x-6 gap-y-0.5 text-[12px] sm:grid-cols-2">{Object.entries(r.values).slice(0, 8).map(([k, v]) => <div key={k}><dt className="inline text-muted">{k.replace(/_/g, ' ')}: </dt><dd className="inline break-words">{showValue(v)}</dd></div>)}</dl>
                        <Link className="btn btn-outline btn-sm" to={`/algorithm/${r.algorithm}?image=${r.input_image_id}`}>Open this step in its workspace</Link>
                      </div>
                    </div>
                  ) : !busy && image && !err && <p className="text-[13px] text-muted">Waiting for results…</p>}
                </li>
              )
            })}
          </ol>
          {res && <p className="mono text-[12px] text-muted"><Play size={11} className="mr-1 inline" aria-hidden />Pipeline of {res.steps.length} step(s) took {ms(res.total_time_ms)}. Intermediate images are temporary (deleted after an hour); the pipeline configuration can be saved.</p>}
        </div>
      </div>
    </Section>
  )
}

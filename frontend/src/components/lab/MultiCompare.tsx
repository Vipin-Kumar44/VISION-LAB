import { Loader2, Plus, X } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../../services/api'
import { defaultParams } from '../../stores/workspace'
import type { AlgorithmMeta, Category, ImageRecord, Params } from '../../types/api'
import { fixed, ms } from '../../utils/format'
import { ImageSource } from '../algorithm-workspace/ImageSource'
import { ParameterPanel } from '../algorithm-workspace/ParameterPanel'
import { Banner, Section } from '../common/ui'
import { AlgorithmSelect } from './AlgorithmSelect'

interface Slot { key: string; algorithm: string; params: Params }
interface Out { images: { output: string }; processing_time_ms: number; notices?: string[]; change_analysis: { difference?: { mean_abs_difference: number; ssim: number } | null }; output_metadata: { width: number; height: number } }
const uid = () => Math.random().toString(36).slice(2, 9)

/** Run several algorithms on the SAME image (real backend runs) and compare outputs and metrics side by side. */
export function MultiCompare({ algos, cats }: { algos: AlgorithmMeta[]; cats: Category[] }) {
  const impl = useMemo(() => algos.filter((a) => a.status === 'implemented'), [algos])
  const byId = useMemo(() => new Map(algos.map((a) => [a.id, a])), [algos])
  const mk = (id: string): Slot => ({ key: uid(), algorithm: id, params: byId.get(id) ? defaultParams(byId.get(id)!) : {} })
  const [image, setImage] = useState<ImageRecord | null>(null)
  const [slots, setSlots] = useState<Slot[]>([])
  const [outs, setOuts] = useState<Record<string, Out | string>>({})
  const [busy, setBusy] = useState(false)
  const seq = useRef(0)

  useEffect(() => { api.imageInfo('sample-astronaut').then(setImage).catch(() => undefined) }, [])
  useEffect(() => { if (algos.length && slots.length === 0) setSlots(['median_filter', 'bilateral_filter', 'gaussian_blur'].filter((i) => byId.has(i)).map(mk)) /* eslint-disable-next-line react-hooks/exhaustive-deps */ }, [algos.length])

  const key = JSON.stringify(slots.map((s) => [s.algorithm, s.params]))
  useEffect(() => {
    if (!image || !slots.length) return
    const ctrl = new AbortController(); const mine = ++seq.current; setBusy(true)
    const t = setTimeout(async () => {
      const next: Record<string, Out | string> = {}
      await Promise.all(slots.map(async (s) => {
        try { next[s.key] = (await api.processGeneric(s.algorithm, image.id, s.params, ctrl.signal)) as unknown as Out }
        catch (e) { if ((e as Error).name !== 'AbortError') next[s.key] = (e as Error).message }
      }))
      if (mine === seq.current && !ctrl.signal.aborted) { setOuts(next); setBusy(false) }
    }, 300)
    return () => { clearTimeout(t); ctrl.abort() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [image?.id, key])

  const [pick, setPick] = useState('sobel_x_and_y')
  return (
    <Section kicker="Multi-algorithm comparison" title="Same image, different algorithms"
      aside={busy ? <span className="flex items-center gap-2 text-[13px] text-muted"><Loader2 size={14} className="animate-spin" aria-hidden />Computing…</span> : undefined}>
      <div className="grid gap-6 lg:grid-cols-[320px_minmax(0,1fr)]">
        <div className="space-y-4">
          <ImageSource image={image} onPick={setImage} />
          <div className="space-y-2"><label htmlFor="cmp-add" className="text-[13px] font-semibold">Add an algorithm (max 4)</label>
            <AlgorithmSelect id="cmp-add" algos={impl} cats={cats} value={pick} onChange={setPick} label="Algorithm to compare" />
            <button className="btn btn-outline btn-sm" disabled={slots.length >= 4 || !byId.has(pick)} onClick={() => setSlots([...slots, mk(pick)])}><Plus size={14} aria-hidden /> Add</button></div>
        </div>
        <div className="min-w-0">
          {slots.length === 0 && <Banner kind="note">Add at least one algorithm.</Banner>}
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {slots.map((s) => {
              const a = byId.get(s.algorithm)!; const o = outs[s.key]
              return (
                <figure key={s.key} className="card flex flex-col overflow-hidden">
                  <div className="flex items-center justify-between gap-2 border-b border-rule px-3 py-2"><p className="font-display text-[18px] leading-tight">{a.name}</p>
                    <button className="btn btn-quiet btn-sm" aria-label={`Remove ${a.name}`} onClick={() => setSlots(slots.filter((x) => x.key !== s.key))}><X size={14} aria-hidden /></button></div>
                  {typeof o === 'string' ? <div className="p-3"><Banner kind="error">{o}</Banner></div>
                    : o ? <img src={o.images.output} alt={`${a.name} output`} className="aspect-square w-full bg-wash object-contain" style={o.output_metadata.width < 80 ? { imageRendering: 'pixelated' } : undefined} />
                      : <div className="grid aspect-square place-items-center text-muted"><Loader2 className="animate-spin" aria-hidden /></div>}
                  <figcaption className="space-y-1 p-3">
                    {typeof o !== 'string' && o && (
                      <dl className="mono grid grid-cols-[auto_1fr] gap-x-3 text-[12px]">
                        <dt className="text-muted">size</dt><dd>{o.output_metadata.width}×{o.output_metadata.height}</dd>
                        {o.change_analysis.difference && <><dt className="text-muted">mean abs diff</dt><dd>{fixed(o.change_analysis.difference.mean_abs_difference, 3)}</dd><dt className="text-muted">SSIM</dt><dd>{fixed(o.change_analysis.difference.ssim, 4)}</dd></>}
                        <dt className="text-muted">time</dt><dd>{ms(o.processing_time_ms)}</dd>
                      </dl>
                    )}
                    {typeof o !== 'string' && o?.notices?.map((n) => <p key={n} className="text-[11.5px] leading-snug text-muted">{n}</p>)}
                    <details className="text-[12.5px]"><summary className="cursor-pointer font-semibold">Parameters</summary>
                      <div className="mt-2"><ParameterPanel defs={a.params} params={s.params} onChange={(patch) => setSlots((ss) => ss.map((x) => (x.key === s.key ? { ...x, params: { ...x.params, ...patch } } : x)))} /></div></details>
                  </figcaption>
                </figure>
              )
            })}
          </div>
          <p className="mt-3 text-[13px] text-muted">Metrics compare each output with the original image where that is meaningful (outputs that are not modified copies of the input, or that change size, show none). Different algorithms may answer different questions, so a lower difference is not automatically “better”.</p>
        </div>
      </div>
    </Section>
  )
}

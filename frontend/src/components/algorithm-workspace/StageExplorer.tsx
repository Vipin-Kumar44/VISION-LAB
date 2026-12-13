import { ChevronLeft, ChevronRight, Pause, Play } from 'lucide-react'
import { useEffect, useState } from 'react'
import { cn } from '../../utils/cn'
import { fixed } from '../../utils/format'
import { MatrixGrid } from '../mathematics/MatrixGrid'
import { Banner, Segmented } from '../common/ui'
import { KernelView } from '../visualizations/KernelView'
import type { InspectResult, ProcessResult } from '../../types/api'

const KIND: Record<string, { label: string; live: boolean }> = {
  image: { label: 'computed image', live: true },
  matrix: { label: 'computed numbers', live: true },
  on_demand: { label: 'computed for the selected pixel', live: true },
  conceptual: { label: 'conceptual step', live: false },
}

export function StageExplorer({ result, inspect, selected }: { result: ProcessResult; inspect: InspectResult | null; selected: { x: number; y: number } | null }) {
  const stages = result.stages
  const [i, setI] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [ci, setCi] = useState(0)
  useEffect(() => {
    if (!playing) return
    const id = setInterval(() => setI((v) => { if (v + 1 >= stages.length) { setPlaying(false); return v } return v + 1 }), 2400)
    return () => clearInterval(id)
  }, [playing, stages.length])

  const st = stages[Math.min(i, stages.length - 1)]
  const ch = inspect?.channels[Math.min(ci, (inspect?.channels.length ?? 1) - 1)]
  const url = st.image ? result.images[st.image] : null
  const { width, height } = result.input_metadata
  const pixelated = Math.max(width, height) < 160

  return (
    <div>
      <ol className="mb-4 flex gap-1 overflow-x-auto pb-2" aria-label="Processing stages">
        {stages.map((s, idx) => (
          <li key={s.id}>
            <button type="button" aria-current={idx === i ? 'step' : undefined} onClick={() => { setI(idx); setPlaying(false) }}
              className={cn('flex min-w-[8.5rem] flex-col items-start rounded-[3px] border px-3 py-2 text-left transition-colors',
                idx === i ? 'border-ember bg-paper shadow-[inset_0_-3px_0_var(--color-ember)]' : 'border-rule bg-ivory hover:border-charcoal')}>
              <span className="mono text-[11px] text-muted">{String(idx + 1).padStart(2, '0')}</span>
              <span className="text-[13.5px] font-semibold leading-tight">{s.title}</span>
              <span className={cn('tag mt-1.5', KIND[s.kind].live ? 'tag-live' : 'tag-planned')}>{KIND[s.kind].label}</span>
            </button>
          </li>
        ))}
      </ol>

      <div className="mb-3 flex items-center gap-2">
        <button className="btn btn-quiet btn-sm" aria-label="Previous stage" disabled={i === 0} onClick={() => { setPlaying(false); setI(i - 1) }}><ChevronLeft size={15} /></button>
        <button className="btn btn-quiet btn-sm" aria-label="Next stage" disabled={i + 1 >= stages.length} onClick={() => { setPlaying(false); setI(i + 1) }}><ChevronRight size={15} /></button>
        <button className="btn btn-outline btn-sm" onClick={() => { if (i + 1 >= stages.length) setI(0); setPlaying(!playing) }}>
          {playing ? <Pause size={14} aria-hidden /> : <Play size={14} aria-hidden />}{playing ? 'Pause' : 'Play through'}
        </button>
        {inspect && inspect.channels.length > 1 && st.kind === 'on_demand' && (
          <Segmented label="Channel" value={String(ci)} onChange={(v) => setCi(+v)} options={inspect.channels.map((c, idx) => ({ value: String(idx), label: c.channel }))} />
        )}
      </div>

      <div className="rounded-[3px] border border-rule bg-ivory p-4" aria-live="polite">
        <h3 className="font-display text-[22px]">{i + 1}. {st.title}</h3>
        <p className="mt-1 max-w-3xl text-[15px]">{st.explanation}</p>

        <div className="mt-4">
          {url && (
            <div>
              <img src={url} alt={`${st.title} (${st.image})`} className={cn('max-h-[420px] max-w-full rounded-[2px] border border-rule', pixelated && 'pixelated')} />
              {st.id === 'padding' && st.numbers && (
                <p className="mono mt-1 text-[12.5px] text-muted">{st.numbers.padded_width}×{st.numbers.padded_height} px = {width}×{height} + {st.numbers.pad} on each side</p>
              )}
              {st.id === 'convolution' && st.numbers && (
                <p className="mono mt-1 text-[12.5px] text-muted">computed in {fixed(st.numbers.processing_time_ms, 2)} ms · values clipped: {st.numbers.clipped_values}</p>
              )}
            </div>
          )}
          {st.id === 'kernel' && <KernelView kernel={result.kernel} />}
          {st.kind === 'on_demand' && !ch && (
            <Banner kind="note">{selected ? 'Loading the calculation for the selected pixel…' : 'Click a pixel in the images above to see this stage computed for it.'}</Banner>
          )}
          {st.id === 'neighborhood' && ch && inspect && (
            <div>
              <p className="mono mb-1 text-[12.5px] text-muted">pixel ({inspect.x}, {inspect.y}) · {ch.channel} · {inspect.kernel_size}×{inspect.kernel_size} window</p>
              <MatrixGrid values={ch.neighborhood} format={String} mask={inspect.is_padding} gray maxNumeric={11} />
            </div>
          )}
          {st.id === 'weighted' && ch && inspect && (
            <div>
              <p className="mono mb-1 text-[12.5px] text-muted">K(i,j) × I(x+i, y+j)</p>
              <MatrixGrid values={ch.products} format={(v) => v.toFixed(3)} colorize maxNumeric={11} />
            </div>
          )}
          {st.id === 'sum' && ch && inspect && (
            <ol className="mono space-y-1 text-[14px]">
              <li>Σ products = {ch.weighted_sum.toFixed(6)}</li>
              <li>round half-to-even = {ch.rounded}</li>
              <li>clip [0,255] = {ch.clipped}</li>
              <li>actual output = <strong>{ch.output_pixel}</strong> {ch.matches_output ? '✓ equal' : '≠ differs'}</li>
            </ol>
          )}
        </div>
      </div>
    </div>
  )
}

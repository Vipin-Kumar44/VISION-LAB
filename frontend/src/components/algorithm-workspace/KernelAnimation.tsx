import { ChevronLeft, ChevronRight, Pause, Play, RotateCcw } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { cn } from '../../utils/cn'
import { Slider, Segmented } from '../common/ui'
import { HATCH } from '../mathematics/MatrixGrid'
import type { RegionResult } from '../../types/api'

/**
 * Kernel-movement animation over a small selected region (6×6 outputs). Every number
 * (patch values, weighted sums, outputs) is returned by the backend /region endpoint.
 */
export function KernelAnimation({ region }: { region: RegionResult }) {
  const { width: w, height: h, radius: r, patch, patch_is_padding: pad } = region
  const total = w * h
  const [t, setT] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [ci, setCi] = useState(0)
  const timer = useRef<ReturnType<typeof setInterval> | null>(null)
  const k = 2 * r + 1
  const cols = w + 2 * r
  const numeric = cols <= 12
  const cell = numeric ? 34 : Math.max(8, Math.min(14, Math.floor(360 / cols)))

  useEffect(() => { setT(0); setPlaying(false) }, [region])
  useEffect(() => {
    if (timer.current) clearInterval(timer.current)
    if (!playing) return
    timer.current = setInterval(() => setT((v) => {
      if (v + 1 >= total) { setPlaying(false); return v }
      return v + 1
    }), 900 / speed)
    return () => { if (timer.current) clearInterval(timer.current) }
  }, [playing, speed, total])

  const ox = t % w, oy = Math.floor(t / w)
  const sum = region.weighted_sums[oy][ox][ci]
  const out = region.output[oy][ox][ci]
  const names = region.channel_names
  const grid = useMemo(() => patch.map((row) => row.map((px) => px[ci])), [patch, ci])

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-3">
        <button className="btn btn-primary btn-sm" onClick={() => { if (t + 1 >= total) setT(0); setPlaying(!playing) }}>
          {playing ? <Pause size={14} aria-hidden /> : <Play size={14} aria-hidden />}{playing ? 'Pause' : 'Play'}
        </button>
        <button className="btn btn-quiet btn-sm" aria-label="Previous position" disabled={t === 0} onClick={() => { setPlaying(false); setT(t - 1) }}><ChevronLeft size={15} /></button>
        <button className="btn btn-quiet btn-sm" aria-label="Next position" disabled={t + 1 >= total} onClick={() => { setPlaying(false); setT(t + 1) }}><ChevronRight size={15} /></button>
        <button className="btn btn-quiet btn-sm" aria-label="Restart" onClick={() => { setPlaying(false); setT(0) }}><RotateCcw size={14} /></button>
        <label className="flex items-center gap-2 text-[13px] text-muted">Speed
          <span className="w-28"><Slider label="Animation speed" value={speed} min={0.25} max={4} step={0.25} onChange={setSpeed} /></span>
          <span className="mono w-10">{speed}×</span>
        </label>
        {names.length > 1 && <Segmented label="Channel" value={String(ci)} onChange={(v) => setCi(+v)} options={names.map((n, i) => ({ value: String(i), label: n }))} />}
        <span className="mono ml-auto text-[12.5px] text-muted">position {t + 1} / {total}</span>
      </div>

      <div className="flex flex-wrap items-start gap-8">
        <div>
          <p className="eyebrow mb-1.5">Input patch (with border cells)</p>
          <div className="relative inline-block" style={{ width: cols * cell, height: (h + 2 * r) * cell }}>
            <div className="grid" style={{ gridTemplateColumns: `repeat(${cols}, ${cell}px)` }} role="img"
              aria-label={`Input patch; kernel window ${k} by ${k} at output position ${ox}, ${oy}`}>
              {grid.map((row, j) => row.map((v, i) => (
                <div key={`${j}-${i}`} className="mono flex items-center justify-center text-[11px]"
                  style={{ width: cell, height: cell, backgroundColor: `rgb(${v},${v},${v})`, backgroundImage: pad[j][i] ? HATCH : undefined, color: v > 128 ? '#111' : '#fff' }}
                  title={`value ${v}${pad[j][i] ? ' (border cell)' : ''}`}>{numeric ? v : ''}</div>
              )))}
            </div>
            <div aria-hidden className="pointer-events-none absolute border-2 border-ember bg-ember/10 transition-[left,top] duration-200"
              style={{ left: ox * cell, top: oy * cell, width: k * cell, height: k * cell }} />
          </div>
        </div>
        <div>
          <p className="eyebrow mb-1.5">Output so far (actual values)</p>
          <div className="grid gap-[2px]" style={{ gridTemplateColumns: `repeat(${w}, 40px)` }}>
            {Array.from({ length: total }, (_, idx) => {
              const x = idx % w, y = Math.floor(idx / w)
              const done = idx <= t
              const v = region.output[y][x][ci]
              return (
                <div key={idx} className={cn('mono flex h-10 items-center justify-center text-[12px] rounded-[1px]', idx === t && 'ring-2 ring-ember')}
                  style={done ? { background: `rgb(${v},${v},${v})`, color: v > 128 ? '#111' : '#fff' } : { background: '#efe9dc', color: '#b0a77f' }}>
                  {done ? v : '·'}
                </div>
              )
            })}
          </div>
        </div>
        <dl className="mono min-w-[14rem] text-[13px] leading-7">
          <div><dt className="inline text-muted">output pixel: </dt><dd className="inline">({region.x0 + ox}, {region.y0 + oy})</dd></div>
          <div><dt className="inline text-muted">Σ K·I = </dt><dd className="inline">{sum.toFixed(5)}</dd></div>
          <div><dt className="inline text-muted">round + clip = </dt><dd className="inline"><strong>{out}</strong></dd></div>
          <div className="mt-1 max-w-[16rem] font-sans text-[12.5px] leading-snug text-muted">
            The orange window is the {k}×{k} neighbourhood. It moves one pixel per step; the weighted sum of what is inside it becomes the output cell.
          </div>
        </dl>
      </div>
    </div>
  )
}

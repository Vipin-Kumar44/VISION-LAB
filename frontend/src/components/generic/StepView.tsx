import { Check, ChevronLeft, ChevronRight, FastForward, Loader2, Pause, Play, RotateCcw, TriangleAlert } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../../services/api'
import type { AlgorithmMeta, Params, StepsResult } from '../../types/api'
import { NumberGrid, type GridView } from '../common/NumberGrid'
import { Banner, Segmented, Slider } from '../common/ui'
import { MatrixGrid } from '../mathematics/MatrixGrid'
import { cellFormatter } from './formatCell'

interface Props {
  algo: AlgorithmMeta
  imageId: string
  params: Params
  /** selected input pixel (the region follows it) and the sizes needed to map it to output coordinates */
  selected: { x: number; y: number } | null
  inSize: { width: number; height: number }
  outSize: { width: number; height: number }
  onSelect: (x: number, y: number) => void
}

const SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16, 24, 32, 40]
const SIZES = [4, 6, 8, 12, 16, 20, 24, 28]
const MODE_TEXT = {
  window: 'A window slides over the input numbers. At each position the algorithm combines the numbers inside it into one output number.',
  pixel: 'Each output number is computed from the single input number at the same position (no neighbourhood is involved).',
  static: 'This algorithm does not work by sliding a small window, so there is no per-position animation. The numbers of the input and output region are still real values and can be switched between numbers and pixels.',
} as const

export function StepView({ algo, imageId, params, selected, inSize, outSize, onSelect }: Props) {
  const [n, setN] = useState(6)
  const [data, setData] = useState<StepsResult | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [t, setT] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [ci, setCi] = useState(0)
  const [inView, setInView] = useState<GridView>('numbers')
  const [outView, setOutView] = useState<GridView>('numbers')
  const [finished, setFinished] = useState(false)       // "Run all" pressed: every output cell shown

  const sel = selected ?? { x: Math.floor(inSize.width / 2), y: Math.floor(inSize.height / 2) }
  const side = Math.max(1, Math.min(n, outSize.width, outSize.height))
  const cx = Math.min(outSize.width - 1, Math.floor(sel.x * outSize.width / inSize.width))
  const cy = Math.min(outSize.height - 1, Math.floor(sel.y * outSize.height / inSize.height))
  const x0 = Math.max(0, Math.min(outSize.width - side, cx - Math.floor(side / 2)))
  const y0 = Math.max(0, Math.min(outSize.height - side, cy - Math.floor(side / 2)))
  const paramKey = JSON.stringify(params)

  useEffect(() => {
    const ctrl = new AbortController()
    setBusy(true)
    const id = setTimeout(() => {
      api.steps(algo.id, imageId, params, x0, y0, side, side, ctrl.signal)
        .then((d) => { setData(d); setErr(null); setT(0); setPlaying(false); setFinished(false); setBusy(false) })
        .catch((e: Error) => { if (e.name === 'AbortError') return; setErr(e.message); setBusy(false) })
    }, 250)
    return () => { clearTimeout(id); ctrl.abort() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [algo.id, imageId, paramKey, x0, y0, side])

  const total = data?.steps.length ?? 0
  const timer = useRef<ReturnType<typeof setInterval> | null>(null)
  useEffect(() => {
    if (timer.current) clearInterval(timer.current)
    if (!playing) return
    timer.current = setInterval(() => setT((v) => { if (v + 1 >= total) { setPlaying(false); setFinished(true); return v } return v + 1 }), 900 / speed)
    return () => { if (timer.current) clearInterval(timer.current) }
  }, [playing, speed, total])

  const cell = useMemo(() => {
    const cols = data?.input.values[0]?.length ?? 0
    return cols > 34 ? 20 : cols > 26 ? 24 : cols > 22 ? 28 : cols > 16 ? 32 : 38
  }, [data])

  if (err) return (
    <div className="space-y-3">
      <Banner kind="error">{err}</Banner>
      <label className="flex items-center gap-2 text-[13px] text-muted">Region
        <select aria-label="Region size" className="rounded-[3px] border border-rule bg-paper px-2 py-1 text-[13px] text-charcoal" value={n} onChange={(e) => setN(+e.target.value)}>
          {SIZES.map((v) => <option key={v} value={v}>{v}×{v}</option>)}
        </select>
      </label>
    </div>
  )
  if (!data) return <p className="flex items-center gap-2 text-[13px] text-muted" role="status"><Loader2 size={14} className="animate-spin" aria-hidden /> Computing the region on the backend…</p>

  const isStatic = data.mode === 'static'
  const names = data.channel_names_input
  const c = Math.min(ci, names.length - 1)
  const step = data.steps[Math.min(t, total - 1)]
  const win = data.window
  const reg = data.region
  const cols = reg.width
  const outCells = data.output
  const outDone = (r: number, col: number) => isStatic || finished || r * cols + col <= t
  const go = (v: number) => { setPlaying(false); setFinished(false); setT(Math.max(0, Math.min(total - 1, v))) }

  const move = (dx: number, dy: number) => {
    const nx = Math.max(0, Math.min(outSize.width - 1, cx + dx)), ny = Math.max(0, Math.min(outSize.height - 1, cy + dy))
    onSelect(Math.min(inSize.width - 1, Math.round(nx * inSize.width / outSize.width)), Math.min(inSize.height - 1, Math.round(ny * inSize.height / outSize.height)))
  }

  return (
    <div className="space-y-4" id="stepview">
      <p className="max-w-3xl text-[14.5px] text-muted">{MODE_TEXT[data.mode]} <span className="text-charcoal">Click a pixel in the images above, or use the arrows, to move this region.</span></p>

      <div className="flex flex-wrap items-center gap-x-5 gap-y-3 rounded-[3px] border border-rule bg-ivory px-3 py-2.5">
        {!isStatic && (
          <div className="flex flex-wrap items-center gap-2">
            <button className="btn btn-primary btn-sm" onClick={() => { if (finished || t + 1 >= total) { setT(0); setFinished(false) } setPlaying(!playing) }}>
              {playing ? <Pause size={14} aria-hidden /> : <Play size={14} aria-hidden />}{playing ? 'Pause' : 'Play'}
            </button>
            <button className="btn btn-quiet btn-sm" aria-label="Previous position" disabled={t === 0 && !finished} onClick={() => go(finished ? total - 1 : t - 1)}><ChevronLeft size={15} /> Back</button>
            <button className="btn btn-quiet btn-sm" aria-label="Next position: move the window one step" disabled={t + 1 >= total && !finished} onClick={() => go(t + 1)}>Step <ChevronRight size={15} /></button>
            <button className="btn btn-quiet btn-sm" aria-label="Run all positions at once" title="Compute every position instantly" onClick={() => { setPlaying(false); setT(total - 1); setFinished(true) }}><FastForward size={14} /> Run all</button>
            <button className="btn btn-quiet btn-sm" aria-label="Restart" onClick={() => go(0)}><RotateCcw size={14} /></button>
            <label className="flex items-center gap-2 text-[13px] text-muted">Speed
              <span className="w-28"><Slider label="Animation speed" value={Math.max(0, SPEEDS.indexOf(speed))} min={0} max={SPEEDS.length - 1} step={1} onChange={(i) => setSpeed(SPEEDS[Math.round(i)])} /></span>
              <span className="mono w-10">{speed}×</span>
            </label>
          </div>
        )}
        <label className="flex items-center gap-2 text-[13px] text-muted">Region
          <select aria-label="Region size" className="rounded-[3px] border border-rule bg-paper px-2 py-1 text-[13px] text-charcoal" value={n} onChange={(e) => setN(+e.target.value)}>
            {SIZES.map((v) => <option key={v} value={v}>{v}×{v}</option>)}
          </select>
        </label>
        <span className="inline-flex items-center gap-0.5" role="group" aria-label="Move region">
          {([['←', -1, 0], ['↑', 0, -1], ['↓', 0, 1], ['→', 1, 0]] as const).map(([l, dx, dy]) => (
            <button key={l} className="btn btn-quiet btn-sm !px-2" aria-label={`Move region ${l}`} onClick={() => move(dx * Math.max(1, Math.floor(side / 2)), dy * Math.max(1, Math.floor(side / 2)))}>{l}</button>
          ))}
        </span>
        {names.length > 1 && <Segmented label="Channel shown as numbers" value={String(c)} onChange={(v) => setCi(+v)} options={names.map((nm, i) => ({ value: String(i), label: nm }))} />}
        {busy && <Loader2 size={14} className="animate-spin text-muted" aria-label="updating" />}
        {!isStatic && <span className="mono ml-auto text-[12.5px] text-muted">position {Math.min(t, total - 1) + 1} / {total}</span>}
      </div>

      {data.notices.map((m) => <Banner key={m} kind="note">{m}</Banner>)}

      <div className="flex flex-wrap items-start gap-x-8 gap-y-6">
        <div className="min-w-0 max-w-full">
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
            <p className="eyebrow">Input{isStatic ? '' : ' + window'}</p>
            <Segmented label="Input view" value={inView} onChange={setInView} options={[{ value: 'numbers', label: 'Numbers' }, { value: 'image', label: 'Image' }]} />
          </div>
          <div className="max-w-full overflow-auto pb-1">
            <NumberGrid values={data.input.values} view={inView} channel={c} cell={cell} outside={data.input.outside} known={data.input.known}
              label={`Input pixels ${inView === 'numbers' ? 'as numbers, channel ' + names[c] : 'as colours'}${win && step ? `; window ${win.kw} by ${win.kh} at x ${step.wx}, y ${step.wy}` : ''}`}>
              {!isStatic && win && step && (
                <div aria-hidden className="pointer-events-none absolute z-20 border-[3px] border-ember bg-ember/10 transition-[left,top]"
                  style={{ transitionDuration: speed > 4 ? '0ms' : '200ms', left: (step.wx - data.input.x0) * cell, top: (step.wy - data.input.y0) * cell, width: win.kw * cell, height: win.kh * cell }} />
              )}
            </NumberGrid>
          </div>
          <p className="mono mt-1 text-[11.5px] text-muted">pixels x {data.input.x0}–{data.input.x0 + data.input.values[0].length - 1}, y {data.input.y0}–{data.input.y0 + data.input.values.length - 1}</p>
          {data.input.outside.some((r) => r.some(Boolean)) && (
            <p className="mt-1 max-w-sm text-[12px] text-muted">Hatched cells lie outside the image{data.input.border ? <>; their numbers come from the border rule <span className="mono">{data.input.border}</span>.</> : '; this algorithm does not pad, so they are left empty.'}</p>
          )}
        </div>

        <div className="min-w-0 max-w-full">
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
            <p className="eyebrow">Output</p>
            <Segmented label="Output view" value={outView} onChange={setOutView} options={[{ value: 'numbers', label: 'Numbers' }, { value: 'image', label: 'Image' }]} />
          </div>
          <div className="max-w-full overflow-auto pb-1">
            <NumberGrid values={outCells} view={outView} channel={Math.min(c, data.channel_names_output.length - 1)} cell={cell}
              done={outDone} current={isStatic ? undefined : (r, col) => !finished && r * cols + col === t}
              label={`Output pixels ${outView === 'numbers' ? 'as numbers' : 'as colours'}; ${isStatic ? 'all shown' : `${Math.min(t, total - 1) + 1} of ${total} computed`}`} />
          </div>
          <p className="mono mt-1 text-[11.5px] text-muted">pixels x {reg.x0}–{reg.x0 + reg.width - 1}, y {reg.y0}–{reg.y0 + reg.height - 1}</p>
          <p className="mt-0.5 max-w-sm text-[12px] text-muted">These are the algorithm's real output values{isStatic ? '.' : '; a cell fills in when its position has been processed.'}</p>
        </div>
      </div>

      {!isStatic && step && (
        <div className="rounded-[3px] border border-rule bg-paper p-4" aria-live="polite">
          <div className="mb-3 flex flex-wrap items-center gap-x-6 gap-y-1">
            <p className="mono text-[14px]">{finished ? <>all {total} positions done · showing the last: </> : null}output pixel (x = <strong>{step.x}</strong>, y = <strong>{step.y}</strong>){win && win.kh * win.kw > 1 ? <> · window {win.kw}×{win.kh} at input (x = {step.wx}, y = {step.wy})</> : null}</p>
            {step.verified === true && <span className="tag tag-live"><Check size={12} aria-hidden /> recomputed by hand: equals the output</span>}
            {step.verified === false && <span className="tag" style={{ color: '#a94f35', borderColor: '#a94f35' }}><TriangleAlert size={12} aria-hidden /> recomputation differs from the output</span>}
            {step.verified == null && <span className="tag" title="This position has no independent recomputation">not independently re-derived</span>}
          </div>
          {step.lines.length > 0 && <ul className="mono mb-4 space-y-1 text-[13.5px]">{step.lines.map((l, i) => <li key={i}>{l}</li>)}</ul>}
          {step.tables.length > 0 && (
            <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
              {step.tables.map((tb, i) => (
                <div key={i} className="min-w-0">
                  <h4 className="mb-1 text-[15px]">{tb.title}</h4>
                  <MatrixGrid values={tb.matrix} format={cellFormatter(tb.fmt)} colorize={tb.colorize ?? false} gray={!tb.colorize && tb.fmt === 'd'} highlightCenter={false} maxNumeric={13} />
                </div>
              ))}
            </div>
          )}
          {data.verified_all === false && <div className="mt-3"><Banner kind="warn">At least one position in this region does not match the algorithm's output; the numbers above are still what was computed.</Banner></div>}
        </div>
      )}
    </div>
  )
}

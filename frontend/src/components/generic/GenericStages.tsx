import { Pause, Play, SkipBack, SkipForward } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { cn } from '../../utils/cn'
import { MatrixGrid } from '../mathematics/MatrixGrid'
import type { GenericResult, GenericStage } from '../../types/api'
import { cellFormatter, prettyKey, showValue } from './formatCell'

const COLORS = ['#C96B42', '#87947A', '#292B28']

function Plot({ stage }: { stage: GenericStage }) {
  const d = stage.data
  const rows = (d.x as number[]).map((x, i) => {
    const r: Record<string, number> = { x }
    for (const s of d.series as { name: string; y: number[] }[]) r[s.name] = s.y[i]
    return r
  })
  const axis = { fontSize: 11, fontFamily: 'IBM Plex Mono' }
  const tip = { fontFamily: 'IBM Plex Mono', fontSize: 12, background: '#FFFCF5', border: '1px solid #DCD6CB' }
  const common = (
    <>
      <CartesianGrid stroke="#DCD6CB" strokeDasharray="2 3" vertical={false} />
      <XAxis dataKey="x" tick={axis} minTickGap={24} {...(d.kind === 'bar' ? {} : { type: 'number' as const, domain: ['dataMin', 'dataMax'] as [string, string] })} label={{ value: d.xlabel, position: 'insideBottomRight', offset: -2, fontSize: 11 }} />
      <YAxis tick={axis} width={52} label={{ value: d.ylabel, angle: -90, position: 'insideLeft', fontSize: 11 }} />
      <Tooltip contentStyle={tip} />
      {d.series.length > 1 && <Legend wrapperStyle={{ fontSize: 12 }} />}
      {(d.vlines as { x: number; label: string }[]).map((v) => (
        <ReferenceLine key={v.x} x={v.x} stroke="#A94F35" strokeDasharray="4 3" label={{ value: v.label, position: 'top', fontSize: 11, fill: '#A94F35' }} />
      ))}
    </>
  )
  return (
    <div style={{ width: '100%', height: 260 }} role="img" aria-label={`${stage.title}: ${d.series.map((s: { name: string }) => s.name).join(', ')} against ${d.xlabel || 'x'}`}>
      <ResponsiveContainer>
        {d.kind === 'bar' ? (
          <BarChart data={rows} margin={{ top: 16, right: 8, left: 0, bottom: 0 }}>
            {common}
            {d.series.map((s: { name: string }, i: number) => <Bar key={s.name} dataKey={s.name} fill={COLORS[i % 3]} fillOpacity={0.75} isAnimationActive={false} />)}
          </BarChart>
        ) : (
          <LineChart data={rows} margin={{ top: 16, right: 8, left: 0, bottom: 0 }}>
            {common}
            {d.series.map((s: { name: string }, i: number) => <Line key={s.name} dataKey={s.name} stroke={COLORS[i % 3]} dot={false} strokeWidth={2} isAnimationActive={false}
              strokeDasharray={i === 1 && d.series.length === 2 && s.name === 'identity' ? '4 3' : undefined} />)}
          </LineChart>
        )}
      </ResponsiveContainer>
    </div>
  )
}

export function StageBody({ stage, result }: { stage: GenericStage; result: GenericResult }) {
  const src = stage.image ? result.images[stage.image] : null
  const small = stage.size && Math.max(...stage.size) <= 160
  return (
    <div className="space-y-3">
      {stage.kind === 'image' && src && (
        <div className="flex justify-center rounded-[3px] border border-rule bg-wash p-2">
          <img src={src} alt={`${stage.title} (${stage.size?.[0]}×${stage.size?.[1]})`} className="max-h-[480px] max-w-full object-contain"
            style={small ? { imageRendering: 'pixelated', minHeight: 120 } : undefined} />
        </div>
      )}
      {stage.kind === 'matrix' && (
        <MatrixGrid values={stage.data.matrix} format={cellFormatter(stage.data.fmt)} colorize highlightCenter={false} maxNumeric={11} caption={stage.title} />
      )}
      {stage.kind === 'table' && (
        <div className="overflow-x-auto">
          <table className="data">
            <thead><tr>{(stage.data.columns as string[]).map((c) => <th key={c}>{c}</th>)}</tr></thead>
            <tbody>{(stage.data.rows as (string | number)[][]).map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j}>{String(c)}</td>)}</tr>)}</tbody>
          </table>
        </div>
      )}
      {stage.kind === 'plot' && <Plot stage={stage} />}
      {stage.kind === 'conceptual' && <p className="rounded-[3px] border border-dashed border-rule bg-wash p-4 text-[15px]">{stage.explanation}</p>}
      {stage.kind !== 'conceptual' && <p className="text-[14.5px]">{stage.explanation}</p>}
      {stage.numbers && (
        <dl className="mono grid gap-x-8 gap-y-1 text-[12.5px] sm:grid-cols-2">
          {Object.entries(stage.numbers).map(([k, v]) => <div key={k}><dt className="inline text-muted">{prettyKey(k)}: </dt><dd className="inline">{showValue(v)}</dd></div>)}
        </dl>
      )}
    </div>
  )
}

/** Step through the stages the backend actually produced. Nothing here is pre-baked. */
export function GenericStages({ result, index, onIndex }: { result: GenericResult; index: number; onIndex: (i: number) => void }) {
  const [playing, setPlaying] = useState(false)
  const n = result.stages.length
  useEffect(() => {
    if (!playing) return
    const t = setInterval(() => onIndex(((index + 1) % n)), 1600)
    return () => clearInterval(t)
  }, [playing, index, n, onIndex])
  const st = result.stages[Math.min(index, n - 1)]
  return (
    <div>
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <div className="flex gap-1" role="group" aria-label="Stage controls">
          <button className="btn btn-quiet btn-sm" onClick={() => onIndex(Math.max(0, index - 1))} disabled={index === 0} aria-label="Previous stage"><SkipBack size={14} aria-hidden /></button>
          <button className="btn btn-quiet btn-sm" onClick={() => setPlaying(!playing)} aria-label={playing ? 'Pause' : 'Play through stages'}>{playing ? <Pause size={14} aria-hidden /> : <Play size={14} aria-hidden />}</button>
          <button className="btn btn-quiet btn-sm" onClick={() => onIndex(Math.min(n - 1, index + 1))} disabled={index >= n - 1} aria-label="Next stage"><SkipForward size={14} aria-hidden /></button>
        </div>
        <span className="mono text-[12px] text-muted">{index + 1} / {n}</span>
      </div>
      <div className="mb-4 flex gap-2 overflow-x-auto pb-1" role="tablist" aria-label="Processing stages">
        {result.stages.map((s, i) => (
          <button key={s.id} role="tab" aria-selected={i === index} onClick={() => onIndex(i)}
            className={cn('shrink-0 rounded-[3px] border px-3 py-1.5 text-left text-[13px] transition-colors', i === index ? 'border-charcoal bg-charcoal text-paper' : 'border-rule bg-paper hover:border-charcoal')}>
            <span className="mono mr-1.5 opacity-70">{i + 1}</span>{s.title}
          </button>
        ))}
      </div>
      <div role="tabpanel" aria-label={st.title}>
        <h3 className="mb-2 flex flex-wrap items-center gap-2 font-display text-[22px]">
          {st.title}
          <span className={cn('tag', st.label === 'computed' ? 'tag-live' : 'tag-planned')} title={st.label === 'computed' ? 'Produced by the backend from your image' : 'Explanatory text, not a computed result'}>{st.label}</span>
        </h3>
        <StageBody stage={st} result={result} />
      </div>
    </div>
  )
}

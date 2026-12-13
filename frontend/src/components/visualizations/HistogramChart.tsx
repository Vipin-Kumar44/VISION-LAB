import { useMemo, useState } from 'react'
import { Area, AreaChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Segmented } from '../common/ui'

const COLORS = { input: '#87947A', output: '#C96B42' } // olive-green vs burnt orange: distinguishable in grayscale too (different lightness)

export function HistogramChart({ input, output, channels }: { input: number[][]; output: number[][]; channels: string[] }) {
  const [ch, setCh] = useState(0)
  const [log, setLog] = useState(false)
  const f = (n: number) => (log ? Math.log10(1 + n) : n)
  const data = useMemo(() => input[ch].map((v, i) => ({ v: i, Original: f(v), Output: f(output[ch][i]) })),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [input, output, ch, log])
  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-3">
        {channels.length > 1 && (
          <Segmented label="Channel" value={String(ch)} onChange={(v) => setCh(+v)} options={channels.map((c, i) => ({ value: String(i), label: c }))} />
        )}
        <Segmented label="Scale" value={log ? 'log' : 'lin'} onChange={(v) => setLog(v === 'log')} options={[{ value: 'lin', label: 'Linear' }, { value: 'log', label: 'Log count' }]} />
      </div>
      <div style={{ width: '100%', height: 240 }}>
        <ResponsiveContainer>
          <AreaChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid stroke="#DCD6CB" strokeDasharray="2 3" vertical={false} />
            <XAxis dataKey="v" tick={{ fontSize: 11, fontFamily: 'IBM Plex Mono' }} ticks={[0, 64, 128, 192, 255]} label={{ value: 'intensity', position: 'insideBottomRight', offset: -2, fontSize: 11 }} />
            <YAxis tick={{ fontSize: 11, fontFamily: 'IBM Plex Mono' }} width={46} label={{ value: log ? 'log₁₀(1+count)' : 'count', angle: -90, position: 'insideLeft', fontSize: 11 }} />
            <Tooltip contentStyle={{ fontFamily: 'IBM Plex Mono', fontSize: 12, background: '#FFFCF5', border: '1px solid #DCD6CB' }} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Area type="stepAfter" dataKey="Original" stroke={COLORS.input} fill={COLORS.input} fillOpacity={0.35} isAnimationActive={false} />
            <Area type="stepAfter" dataKey="Output" stroke={COLORS.output} fill={COLORS.output} fillOpacity={0.3} isAnimationActive={false} />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-1 text-[12.5px] text-muted">Pixel counts per intensity level ({channels[ch]} channel). Blurring typically fills in the extremes and narrows the spread.</p>
    </div>
  )
}

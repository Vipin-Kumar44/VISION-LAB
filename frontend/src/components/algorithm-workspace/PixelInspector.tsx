import { useState } from 'react'
import { fixed, weight } from '../../utils/format'
import { MatrixGrid } from '../mathematics/MatrixGrid'
import { Equation } from '../mathematics/Equation'
import { Banner, Segmented } from '../common/ui'
import type { InspectResult } from '../../types/api'
import { Check, TriangleAlert } from 'lucide-react'

export function Swatch({ values, label }: { values: number[]; label: string }) {
  const [r, g, b] = values.length === 1 ? [values[0], values[0], values[0]] : values
  return (
    <span className="inline-flex items-center gap-2">
      <span aria-hidden className="inline-block h-5 w-5 rounded-[2px] border border-charcoal/40" style={{ background: `rgb(${r},${g},${b})` }} />
      <span className="mono text-[13px]">{label} ({values.join(', ')})</span>
    </span>
  )
}

export function PixelInspector({ data, equation }: { data: InspectResult; equation?: string }) {
  const [ci, setCi] = useState(0)
  const ch = data.channels[Math.min(ci, data.channels.length - 1)]
  const k = data.kernel_size
  const compact = k > 11
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-x-8 gap-y-2">
        <p className="mono text-[15px]">pixel (x = <strong>{data.x}</strong>, y = <strong>{data.y}</strong>)</p>
        <Swatch label="input" values={data.channels.map((c) => c.input_pixel)} />
        <Swatch label="output" values={data.channels.map((c) => c.output_pixel)} />
      </div>
      {data.channels.length > 1 && (
        <Segmented label="Channel" value={String(ci)} onChange={(v) => setCi(+v)} options={data.channels.map((c, i) => ({ value: String(i), label: c.channel }))} />
      )}
      {equation && <Equation tex={equation} />}
      <div className="grid gap-6 xl:grid-cols-3">
        <div>
          <h4 className="mb-1.5 text-[17px]">1 · Neighbourhood <span className="mono text-[12px] text-muted">I(x+i, y+j)</span></h4>
          <MatrixGrid values={ch.neighborhood} format={(v) => String(v)} mask={data.is_padding} gray maxNumeric={11}
            title={(v, r, c) => {
              const s = data.source_coordinates[r][c]
              const pad = data.is_padding[r][c]
              return `value ${v} at offset (${c - data.radius}, ${r - data.radius})` + (pad ? (s ? ` - border cell copied from image pixel (${s[0]}, ${s[1]})` : ' - border cell, constant 0') : '')
            }} />
          <p className="mt-1 text-[12px] text-muted">Hatched orange cells lie outside the image (border handling).</p>
        </div>
        <div>
          <h4 className="mb-1.5 text-[17px]">2 · Kernel weights <span className="mono text-[12px] text-muted">K(i, j)</span></h4>
          <MatrixGrid values={data.kernel} format={(v) => weight(v, 4)} colorize maxNumeric={11} />
        </div>
        <div>
          <h4 className="mb-1.5 text-[17px]">3 · Products <span className="mono text-[12px] text-muted">K · I</span></h4>
          <MatrixGrid values={ch.products} format={(v) => v.toFixed(compact ? 2 : 3)} colorize maxNumeric={11}
            title={(v) => `product = ${v}`} />
        </div>
      </div>
      <div className="rounded-[3px] border border-rule bg-ivory p-4">
        <p className="eyebrow mb-2">Summation → output pixel ({ch.channel})</p>
        <ol className="mono space-y-1 text-[13.5px]">
          <li>S = Σ K·I = <strong>{ch.weighted_sum.toFixed(6)}</strong></li>
          <li>round half-to-even → <strong>{ch.rounded}</strong></li>
          <li>clip to [0, 255] → <strong>{ch.clipped}</strong></li>
          <li className="flex flex-wrap items-center gap-2">
            actual output pixel from the processed image → <strong>{ch.output_pixel}</strong>
            {ch.matches_output
              ? <span className="tag tag-live"><Check size={12} aria-hidden /> matches</span>
              : <span className="tag" style={{ color: '#a94f35', borderColor: '#a94f35' }}><TriangleAlert size={12} aria-hidden /> differs</span>}
          </li>
        </ol>
        {!ch.matches_output && (
          <p className="mt-2 text-[12.5px] text-muted">The explicit 2-D sum and the full-image two-pass computation differ by about 1e-13; they can round differently only when S is within that distance of a half-integer.</p>
        )}
      </div>
      <Banner kind="note">
        <strong>Border:</strong> {data.border_explanation} {data.dependency}
        {data.touches_border && <> (Showing {data.padding_cells}/{data.total_cells} border cells.)</>}
      </Banner>
      <p className="sr-only">Input value {fixed(ch.input_pixel, 0)}, output {ch.output_pixel}.</p>
    </div>
  )
}

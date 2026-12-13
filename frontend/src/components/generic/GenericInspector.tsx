import { Check, TriangleAlert } from 'lucide-react'
import { useState } from 'react'
import { Banner, Segmented } from '../common/ui'
import { MatrixGrid } from '../mathematics/MatrixGrid'
import { Swatch } from '../algorithm-workspace/PixelInspector'
import type { GenericInspect } from '../../types/api'
import { cellFormatter } from './formatCell'

export function GenericInspector({ data }: { data: GenericInspect }) {
  const [ci, setCi] = useState(0)
  const c = Math.min(ci, data.channel_names_input.length - 1)
  const mask = data.patch_inside.map((r) => r.map((v) => !v))
  const hasOut = data.output_patch && data.output_pixel
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-x-8 gap-y-2">
        <p className="mono text-[15px]">pixel (x = <strong>{data.x}</strong>, y = <strong>{data.y}</strong>)</p>
        <Swatch label="input" values={data.input_pixel} />
        {hasOut && <Swatch label="output" values={data.output_pixel!} />}
        {data.verified === true && <span className="tag tag-live"><Check size={12} aria-hidden /> recomputed by hand: equals output</span>}
        {data.verified === false && <span className="tag" style={{ color: '#a94f35', borderColor: '#a94f35' }}><TriangleAlert size={12} aria-hidden /> differs from output</span>}
        {data.verified == null && <span className="tag" title="This algorithm has no independent per-pixel recomputation">not independently re-derived</span>}
      </div>
      {data.channel_names_input.length > 1 && (
        <Segmented label="Channel" value={String(c)} onChange={(v) => setCi(+v)} options={data.channel_names_input.map((n, i) => ({ value: String(i), label: n }))} />
      )}
      <div className="grid gap-6 md:grid-cols-2">
        <div>
          <h4 className="mb-1.5 text-[17px]">Input neighbourhood <span className="mono text-[12px] text-muted">7×7</span></h4>
          <MatrixGrid values={data.input_patch[c]} format={(v) => String(v)} mask={mask} gray />
          <p className="mt-1 text-[12px] text-muted">Hatched cells lie outside the image (shown as the nearest edge value).</p>
        </div>
        {hasOut ? (
          <div>
            <h4 className="mb-1.5 text-[17px]">Output neighbourhood <span className="mono text-[12px] text-muted">7×7</span></h4>
            <MatrixGrid values={data.output_patch![Math.min(c, data.output_patch!.length - 1)]} format={(v) => String(v)} mask={mask} gray />
          </div>
        ) : data.note ? <Banner kind="note">{data.note}</Banner> : null}
      </div>
      {data.lines.length > 0 && (
        <div className="rounded-[3px] border border-rule bg-ivory p-4">
          <p className="eyebrow mb-2">Calculation for this pixel</p>
          <ul className="mono space-y-1 text-[13.5px]">{data.lines.map((l, i) => <li key={i}>{l}</li>)}</ul>
        </div>
      )}
      {data.tables.length > 0 && (
        <div className="grid gap-6 md:grid-cols-2 xl:grid-cols-3">
          {data.tables.map((t, i) => (
            <div key={i}>
              <h4 className="mb-1.5 text-[16px]">{t.title}</h4>
              <MatrixGrid values={t.matrix} format={cellFormatter(t.fmt)} colorize={t.colorize ?? false} gray={!t.colorize && t.fmt === 'd'} highlightCenter={false} maxNumeric={11} />
            </div>
          ))}
        </div>
      )}
      {data.notices.map((n) => <Banner key={n} kind="note">{n}</Banner>)}
      <Banner kind="note"><strong>Locality.</strong> {data.dependency}</Banner>
    </div>
  )
}

import { cn } from '../../utils/cn'
import { HATCH } from '../mathematics/MatrixGrid'

export type GridView = 'numbers' | 'image'

interface Props {
  /** rows × cols × channels of 0-255 values */
  values: number[][][]
  view: GridView
  /** channel whose number is printed in numbers view */
  channel: number
  cell: number
  /** cells outside the image (hatched) */
  outside?: boolean[][]
  /** false = value unknown (outside the image and no border rule): drawn hatched and empty */
  known?: boolean[][]
  /** per-cell state for an output that fills in step by step (undefined = all done) */
  done?: (r: number, c: number) => boolean
  /** ring the cell for the current step */
  current?: (r: number, c: number) => boolean
  label: string
  children?: React.ReactNode
}

const bgOf = (px: number[], view: GridView, ci: number) => {
  if (view === 'image') return px.length === 1 ? `rgb(${px[0]},${px[0]},${px[0]})` : `rgb(${px[0]},${px[1]},${px[2]})`
  const v = px[Math.min(ci, px.length - 1)]
  return `rgb(${v},${v},${v})`
}
const lum = (px: number[]) => (px.length === 1 ? px[0] : 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2])

/**
 * A grid of pixels shown either as the numbers themselves (one channel at a time) or as the pixels' real colours.
 * Children are positioned over the grid (e.g. the sliding window).
 */
export function NumberGrid({ values, view, channel, cell, outside, known, done, current, label, children }: Props) {
  const rows = values.length, cols = values[0]?.length ?? 0
  const font = cell >= 38 ? 12 : cell >= 30 ? 11 : cell >= 26 ? 10 : 8.5
  return (
    <div className="relative inline-block" style={{ width: cols * cell, height: rows * cell }}>
      <div role="img" aria-label={label} className="grid" style={{ gridTemplateColumns: `repeat(${cols}, ${cell}px)` }}>
        {values.map((row, r) => row.map((px, c) => {
          const pending = done ? !done(r, c) : false
          const unknown = known ? !known[r][c] : false
          const out = outside?.[r]?.[c]
          const v = px[Math.min(channel, px.length - 1)]
          const dark = view === 'image' ? lum(px) < 128 : v < 128
          return (
            <div key={`${r}-${c}`} className={cn('mono flex items-center justify-center', current?.(r, c) && 'z-10 ring-2 ring-ember ring-inset')}
              style={{
                width: cell, height: cell, fontSize: font, boxShadow: 'inset 0 0 0 0.5px rgba(41,43,40,.28)',
                backgroundColor: pending || unknown ? '#efe9dc' : bgOf(px, view, channel), color: pending || unknown ? '#b0a77f' : dark ? '#fff' : '#111',
                backgroundImage: out ? HATCH : undefined,
              }}
              title={pending ? 'not computed yet' : unknown ? 'outside the image' : `${out ? 'outside the image (border rule) · ' : ''}${px.length > 1 ? `R${px[0]} G${px[1]} B${px[2]}` : `value ${px[0]}`}`}>
              {pending ? '·' : unknown ? '' : view === 'numbers' ? v : ''}
            </div>
          )
        }))}
      </div>
      {children}
    </div>
  )
}

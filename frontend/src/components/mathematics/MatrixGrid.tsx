import { cn } from '../../utils/cn'

/** Sequential warm ramp, paper -> deep terracotta. A true sequential scale: lightness encodes magnitude. */
export function heat(t: number): string {
  const a = [255, 252, 245], b = [122, 46, 28]
  const u = Math.max(0, Math.min(1, t))
  const c = a.map((v, i) => Math.round(v + (b[i] - v) * Math.pow(u, 0.85)))
  return `rgb(${c[0]},${c[1]},${c[2]})`
}
/** Diagonal hatch marking cells that lie outside the image (readable at any cell size). */
export const HATCH = 'repeating-linear-gradient(45deg, rgba(201,107,66,.75) 0 2px, transparent 2px 5px)'
export const inkFor = (t: number) => (t > 0.55 ? '#fffcf5' : '#292b28')

interface Props {
  values: number[][]
  format: (v: number) => string
  /** true = cell is padding (outside the image) */
  mask?: boolean[][]
  /** colour cells by normalised value */
  colorize?: boolean
  min?: number; max?: number
  highlightCenter?: boolean
  title?: (v: number, r: number, c: number) => string
  /** grids wider than this switch to colour-only cells (numbers unreadable) */
  maxNumeric?: number
  caption?: string
  gray?: boolean
}

export function MatrixGrid({ values, format, mask, colorize, min, max, highlightCenter = true, title, maxNumeric = 11, caption, gray }: Props) {
  const n = values.length, m = values[0]?.length ?? 0
  const flat = values.flat()
  const lo = min ?? Math.min(...flat), hi = max ?? Math.max(...flat)
  const numeric = m <= maxNumeric
  const cell = numeric ? 'min-w-[3.3rem] px-1.5 py-1 text-[12px]' : 'h-[13px] w-[13px]'
  return (
    <div className="overflow-x-auto">
      <table className="border-separate border-spacing-[2px]" role="table" aria-label={caption}>
        <tbody>
          {values.map((row, r) => (
            <tr key={r}>
              {row.map((v, c) => {
                const t = hi > lo ? (v - lo) / (hi - lo) : 0
                const pad = mask?.[r]?.[c]
                const centre = highlightCenter && r === (n - 1) / 2 && c === (m - 1) / 2
                const bg = colorize ? heat(t) : gray ? `rgb(${v},${v},${v})` : undefined
                const ink = colorize ? inkFor(t) : gray ? (v > 128 ? '#111' : '#fff') : undefined
                return (
                  <td key={c} title={title ? title(v, r, c) : format(v)}
                    style={{ backgroundColor: bg, color: ink, backgroundImage: pad ? HATCH : undefined }}
                    className={cn('mono text-center align-middle rounded-[1px]', cell,
                      !bg && 'bg-wash',
                      centre && 'ring-2 ring-charcoal ring-inset')}>
                    {numeric ? format(v) : ''}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

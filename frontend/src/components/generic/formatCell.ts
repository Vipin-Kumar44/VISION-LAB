/** Format a matrix cell according to the backend's format hint (printf-like: "d", "g", ".3f"). */
export function cellFormatter(fmt?: string): (v: number) => string {
  if (fmt === 'd') return (v) => String(Math.round(v))
  const m = /^\.(\d+)f$/.exec(fmt ?? '')
  if (m) return (v) => v.toFixed(Number(m[1]))
  return (v) => (Number.isInteger(v) ? String(v) : String(Number(v.toPrecision(4))))
}

/** Compact, honest display of an arbitrary computed value (numbers keep their precision). */
export function showValue(v: unknown): string {
  if (v === null || v === undefined) return '-'
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : String(Number(v.toPrecision(6)))
  if (typeof v === 'boolean') return v ? 'yes' : 'no'
  if (typeof v === 'string') return v
  const s = JSON.stringify(v, (_k, x) => (typeof x === 'number' && !Number.isInteger(x) ? Number(x.toPrecision(5)) : x))
  return s.length > 220 ? s.slice(0, 217) + '…' : s
}

export const prettyKey = (k: string) => k.replace(/_/g, ' ')

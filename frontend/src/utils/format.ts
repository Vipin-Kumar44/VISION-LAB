/** Number formatting helpers. Values are shown with explicit precision - never silently rounded to look tidy. */
export function fixed(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '-'
  return v.toFixed(digits)
}

/** Small weights (kernel entries) in fixed notation when readable, otherwise scientific. */
export function weight(v: number, digits = 5): string {
  if (v === 0) return '0'
  if (Math.abs(v) < 10 ** -digits) return v.toExponential(1)
  return v.toFixed(digits)
}

export function bytes(n: number): string {
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`
  return `${(n / 1024 / 1024).toFixed(2)} MB`
}

export function ms(v: number): string {
  return v < 10 ? `${v.toFixed(2)} ms` : v < 1000 ? `${v.toFixed(0)} ms` : `${(v / 1000).toFixed(2)} s`
}

export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

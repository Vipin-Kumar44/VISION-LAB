import { useState } from 'react'

/** Simple wipe comparison for showcase use (the workspace uses the full zoomable ZoomPair). */
export function BeforeAfter({ before, after, width, height, beforeLabel = 'Original', afterLabel = 'Processed' }: {
  before: string; after: string; width: number; height: number; beforeLabel?: string; afterLabel?: string
}) {
  const [p, setP] = useState(50)
  return (
    <figure>
      <div className="relative overflow-hidden rounded-[3px] border border-charcoal/70 bg-paper" style={{ aspectRatio: `${width} / ${height}` }}>
        <img src={before} alt={beforeLabel} className="absolute inset-0 h-full w-full object-cover" />
        <img src={after} alt={afterLabel} className="absolute inset-0 h-full w-full object-cover" style={{ clipPath: `inset(0 0 0 ${p}%)` }} />
        <div aria-hidden className="absolute inset-y-0 w-0.5 bg-ember" style={{ left: `${p}%` }} />
        <span className="mono absolute left-2 top-2 rounded-[2px] bg-charcoal/80 px-1.5 py-0.5 text-[11px] text-paper">{beforeLabel}</span>
        <span className="mono absolute right-2 top-2 rounded-[2px] bg-charcoal/80 px-1.5 py-0.5 text-[11px] text-paper">{afterLabel}</span>
      </div>
      <input type="range" min={0} max={100} value={p} onChange={(e) => setP(+e.target.value)} aria-label="Before and after position" className="mt-2 w-full accent-[#c96b42]" />
    </figure>
  )
}

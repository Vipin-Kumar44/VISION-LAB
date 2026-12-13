import { Maximize2, ZoomIn, ZoomOut } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { clamp } from '../../utils/format'
import { Segmented } from '../common/ui'

interface Props {
  width: number
  height: number
  leftUrl: string
  rightUrl: string
  leftLabel: string
  rightLabel: string
  selected: { x: number; y: number } | null
  onSelect: (x: number, y: number) => void
  /** kernel radius: draws the k x k window around the selected pixel */
  radius?: number
}

const MAX_ZOOM = 40

/**
 * Two synchronised viewports (or one wipe viewport). Both share one transform, so zoom and
 * pan stay locked. Clicking - or arrow keys while focused - selects an *image* pixel.
 */
export function ZoomPair({ width, height, leftUrl, rightUrl, leftLabel, rightLabel, selected, onSelect, radius = 0 }: Props) {
  const [view, setView] = useState<'side' | 'wipe'>('side')
  const [wipe, setWipe] = useState(50)
  const [zoom, setZoom] = useState(1)
  const [pan, setPan] = useState({ x: 0, y: 0 })
  const [box, setBox] = useState({ w: 400, h: 300 })
  const refs = [useRef<HTMLDivElement>(null), useRef<HTMLDivElement>(null)]
  const drag = useRef<{ x: number; y: number; px: number; py: number; moved: boolean } | null>(null)

  const fit = Math.min(box.w / width, box.h / height)
  const s = fit * zoom

  const limitPan = useCallback((p: { x: number; y: number }, sc: number) => {
    const cw = width * sc, ch = height * sc
    const x = cw <= box.w ? (box.w - cw) / 2 : clamp(p.x, box.w - cw, 0)
    const y = ch <= box.h ? (box.h - ch) / 2 : clamp(p.y, box.h - ch, 0)
    return { x, y }
  }, [box.w, box.h, width, height])

  // measure the viewport; reset the view when the image dimensions change
  useEffect(() => {
    const el = refs[0].current
    if (!el) return
    const measure = () => setBox({ w: el.clientWidth || 400, h: el.clientHeight || 300 })
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view, width, height])
  useEffect(() => { setZoom(1); setPan({ x: 0, y: 0 }) }, [width, height])

  const zoomAt = useCallback((factor: number, cx: number, cy: number) => {
    const z2 = clamp(zoom * factor, 1, MAX_ZOOM)
    const s2 = fit * z2
    const ix = (cx - effectivePan.x) / s, iy = (cy - effectivePan.y) / s
    setZoom(z2)
    setPan(limitPan({ x: cx - ix * s2, y: cy - iy * s2 }, s2))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [zoom, fit, s, pan, box])

  const effectivePan = limitPan(pan, s)

  // non-passive wheel listener (React's onWheel is passive and cannot preventDefault)
  const zoomRef = useRef(zoomAt)
  zoomRef.current = zoomAt
  useEffect(() => {
    const handlers: [HTMLDivElement, (e: WheelEvent) => void][] = []
    refs.forEach((r) => {
      const el = r.current
      if (!el) return
      const h = (e: WheelEvent) => {
        e.preventDefault()
        const rect = el.getBoundingClientRect()
        zoomRef.current(e.deltaY < 0 ? 1.2 : 1 / 1.2, e.clientX - rect.left, e.clientY - rect.top)
      }
      el.addEventListener('wheel', h, { passive: false })
      handlers.push([el, h])
    })
    return () => handlers.forEach(([el, h]) => el.removeEventListener('wheel', h))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view])

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId)
    drag.current = { x: e.clientX, y: e.clientY, px: effectivePan.x, py: effectivePan.y, moved: false }
  }
  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = drag.current
    if (!d) return
    const dx = e.clientX - d.x, dy = e.clientY - d.y
    if (Math.abs(dx) + Math.abs(dy) > 4) d.moved = true
    if (d.moved) setPan(limitPan({ x: d.px + dx, y: d.py + dy }, s))
  }
  const onPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = drag.current
    drag.current = null
    if (!d || d.moved) return
    const rect = e.currentTarget.getBoundingClientRect()
    const ix = Math.floor((e.clientX - rect.left - effectivePan.x) / s)
    const iy = Math.floor((e.clientY - rect.top - effectivePan.y) / s)
    if (ix >= 0 && iy >= 0 && ix < width && iy < height) onSelect(ix, iy)
  }
  const onKeyDown = (e: React.KeyboardEvent) => {
    const step = e.shiftKey ? 10 : 1
    const cur = selected ?? { x: Math.floor(width / 2), y: Math.floor(height / 2) }
    const move = (dx: number, dy: number) => { e.preventDefault(); onSelect(clamp(cur.x + dx, 0, width - 1), clamp(cur.y + dy, 0, height - 1)) }
    if (e.key === 'ArrowLeft') move(-step, 0)
    else if (e.key === 'ArrowRight') move(step, 0)
    else if (e.key === 'ArrowUp') move(0, -step)
    else if (e.key === 'ArrowDown') move(0, step)
    else if (e.key === '+' || e.key === '=') zoomAt(1.4, box.w / 2, box.h / 2)
    else if (e.key === '-') zoomAt(1 / 1.4, box.w / 2, box.h / 2)
    else if (e.key === '0') { setZoom(1); setPan({ x: 0, y: 0 }) }
  }

  const k = radius * 2 + 1
  const px = 1 / s
  const overlays = selected && (
    <>
      {radius > 0 && (
        <div aria-hidden className="pointer-events-none absolute"
          style={{ left: selected.x - radius, top: selected.y - radius, width: k, height: k,
            outline: `${1.5 * px}px dashed #292b28`, background: 'rgba(201,107,66,0.16)' }} />
      )}
      <div aria-hidden className="pointer-events-none absolute"
        style={{ left: selected.x, top: selected.y, width: 1, height: 1, outline: `${2 * px}px solid #c96b42`, outlineOffset: `${px}px`, background: 'rgba(201,107,66,0.35)' }} />
    </>
  )
  const grid = s >= 9 && (
    <div aria-hidden className="pointer-events-none absolute inset-0"
      style={{ backgroundImage: `linear-gradient(to right, rgba(0,0,0,.22) ${px}px, transparent ${px}px), linear-gradient(to bottom, rgba(0,0,0,.22) ${px}px, transparent ${px}px)`, backgroundSize: '1px 1px' }} />
  )

  // `clip` is applied to an un-transformed wrapper so it is expressed in viewport (screen) space
  const layer = (url: string, alt: string, clip?: string) => (
    <div className="absolute inset-0" style={{ clipPath: clip }}>
      <div className="absolute left-0 top-0 origin-top-left"
        style={{ width, height, transform: `translate(${effectivePan.x}px, ${effectivePan.y}px) scale(${s})` }}>
        <img src={url} alt={alt} width={width} height={height} draggable={false}
          className={`block select-none ${s > 3 ? 'pixelated' : ''}`} style={{ width, height, maxWidth: 'none' }} />
      </div>
    </div>
  )
  const transformed = (children: React.ReactNode) => (
    <div className="absolute left-0 top-0 origin-top-left" style={{ width, height, transform: `translate(${effectivePan.x}px, ${effectivePan.y}px) scale(${s})` }}>
      {children}
    </div>
  )

  const viewport = (i: 0 | 1, content: React.ReactNode, label: string) => (
    <figure className="min-w-0">
      {/* normal-case: the label contains σ, which CSS uppercasing would turn into Σ */}
      <figcaption className="eyebrow mb-1.5 normal-case tracking-normal">{label}</figcaption>
      <div ref={refs[i]} tabIndex={0} role="application"
        aria-label={`${label}. Arrow keys move the selected pixel, plus and minus zoom, zero resets.`}
        onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp} onKeyDown={onKeyDown}
        className="checker relative w-full cursor-crosshair touch-none overflow-hidden rounded-[3px] border border-rule"
        style={{ aspectRatio: `${width} / ${height}`, maxHeight: '68vh' }}>
        {content}
      </div>
    </figure>
  )

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <Segmented label="Comparison layout" value={view} onChange={setView}
          options={[{ value: 'side', label: 'Side by side' }, { value: 'wipe', label: 'Wipe' }]} />
        <div className="flex items-center gap-1.5">
          <span className="mono mr-2 text-[12px] text-muted" aria-live="polite">{Math.round(s * 100)}% · {width}×{height}px</span>
          <button className="btn btn-quiet btn-sm" aria-label="Zoom out" onClick={() => zoomAt(1 / 1.4, box.w / 2, box.h / 2)}><ZoomOut size={15} /></button>
          <button className="btn btn-quiet btn-sm" aria-label="Zoom in" onClick={() => zoomAt(1.4, box.w / 2, box.h / 2)}><ZoomIn size={15} /></button>
          <button className="btn btn-quiet btn-sm" aria-label="Fit to view" onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }) }}><Maximize2 size={15} /></button>
        </div>
      </div>
      {view === 'side' ? (
        <div className="grid gap-4 md:grid-cols-2">
          {viewport(0, <>{layer(leftUrl, leftLabel)}{transformed(<>{grid}{overlays}</>)}</>, leftLabel)}
          {viewport(1, <>{layer(rightUrl, rightLabel)}{transformed(<>{grid}{overlays}</>)}</>, rightLabel)}
        </div>
      ) : (
        <div>
          {viewport(0, <>
            {layer(leftUrl, leftLabel)}
            {layer(rightUrl, rightLabel, `inset(0 0 0 ${wipe}%)`)}
            {transformed(<>{grid}{overlays}</>)}
            <div aria-hidden className="pointer-events-none absolute inset-y-0 w-0.5 bg-ember" style={{ left: `${wipe}%` }} />
          </>, `${leftLabel} | ${rightLabel}`)}
          <label className="mt-2 flex items-center gap-3 text-[13px] text-muted">
            {leftLabel}
            <input type="range" min={0} max={100} value={wipe} onChange={(e) => setWipe(+e.target.value)} aria-label="Wipe position" className="w-full accent-[#c96b42]" />
            {rightLabel}
          </label>
        </div>
      )}
    </div>
  )
}

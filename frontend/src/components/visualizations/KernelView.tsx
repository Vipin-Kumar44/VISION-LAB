import { useEffect, useRef, useState } from 'react'
import { weight } from '../../utils/format'
import { Segmented, Banner } from '../common/ui'
import { MatrixGrid, heat } from '../mathematics/MatrixGrid'
import type { KernelData } from '../../types/api'

function Heatmap({ K, size = 300 }: { K: number[][]; size?: number }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const n = K.length
  const flat = K.flat(), lo = Math.min(...flat), hi = Math.max(...flat)
  useEffect(() => {
    const c = ref.current
    if (!c) return
    const ctx = c.getContext('2d')
    if (!ctx) return
    const cell = size / n
    K.forEach((row, j) => row.forEach((v, i) => {
      ctx.fillStyle = heat(hi > lo ? (v - lo) / (hi - lo) : 0)
      ctx.fillRect(Math.floor(i * cell), Math.floor(j * cell), Math.ceil(cell), Math.ceil(cell))
    }))
  }, [K, n, lo, hi, size])
  return (
    <div className="flex flex-wrap items-center gap-4">
      <canvas ref={ref} width={size} height={size} role="img" style={{ width: size, height: size, maxWidth: '100%' }}
        aria-label={`Heatmap of the ${n} by ${n} kernel. Darker means larger weight.`} className="rounded-[2px] border border-rule" />
      <div className="text-[12px]">
        <div className="mb-1 h-24 w-3 rounded-[1px] border border-rule" style={{ background: `linear-gradient(to top, ${heat(0)}, ${heat(0.5)}, ${heat(1)})` }} aria-hidden />
        <div className="mono">{weight(hi)}</div><div className="mono mt-[3.6rem] text-muted">{weight(lo)}</div>
        <p className="mt-2 max-w-[9rem] text-muted">Darker = larger weight. Linear scale.</p>
      </div>
    </div>
  )
}

/** Orthographic 3-D surface of the kernel weights; height = weight. Drag-free: yaw slider (keyboard friendly). */
function Surface({ K }: { K: number[][] }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const [yaw, setYaw] = useState(0.6)
  const n = K.length, r = (n - 1) / 2
  useEffect(() => {
    const c = ref.current, ctx = c?.getContext('2d')
    if (!c || !ctx) return
    const W = c.width, H = c.height, pitch = 0.95
    ctx.clearRect(0, 0, W, H)
    const flat = K.flat(), lo = Math.min(...flat), hi = Math.max(...flat)
    const sc = (W * 0.72) / (2 * r * 1.5 + 1)
    const hs = Math.max(r, 1) * 1.3
    const P = (i: number, j: number, v: number) => {
      const u = i - r, w = j - r
      const xr = u * Math.cos(yaw) - w * Math.sin(yaw)
      const zr = u * Math.sin(yaw) + w * Math.cos(yaw)
      const h = hi > 0 ? (v / hi) * hs : 0
      return { x: W / 2 + xr * sc, y: H * 0.62 + zr * sc * Math.sin(pitch) - h * sc * Math.cos(pitch), z: zr }
    }
    const quads: { pts: { x: number; y: number }[]; z: number; t: number }[] = []
    for (let j = 0; j < n - 1; j++) for (let i = 0; i < n - 1; i++) {
      const a = P(i, j, K[j][i]), b = P(i + 1, j, K[j][i + 1]), cc = P(i + 1, j + 1, K[j + 1][i + 1]), d = P(i, j + 1, K[j + 1][i])
      const avg = (K[j][i] + K[j][i + 1] + K[j + 1][i + 1] + K[j + 1][i]) / 4
      quads.push({ pts: [a, b, cc, d], z: (a.z + b.z + cc.z + d.z) / 4, t: hi > lo ? (avg - lo) / (hi - lo) : 0 })
    }
    quads.sort((p, q) => p.z - q.z)
    ctx.lineWidth = 0.6
    quads.forEach((q) => {
      ctx.beginPath()
      q.pts.forEach((p, idx) => (idx ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)))
      ctx.closePath()
      ctx.fillStyle = heat(q.t); ctx.fill()
      ctx.strokeStyle = 'rgba(41,43,40,0.35)'; ctx.stroke()
    })
  }, [K, yaw, n, r])
  return (
    <div>
      <canvas ref={ref} width={520} height={340} role="img" style={{ width: '100%', maxWidth: 520 }}
        aria-label={`3D surface of the ${n} by ${n} Gaussian kernel: weight as height.`} className="rounded-[2px] border border-rule bg-paper" />
      <label className="mt-2 flex max-w-[520px] items-center gap-3 text-[13px] text-muted">
        Rotate
        <input type="range" min={0} max={Math.PI * 2} step={0.05} value={yaw} onChange={(e) => setYaw(+e.target.value)}
          aria-label="Rotate surface" className="w-full accent-[#c96b42]" />
      </label>
      <p className="mt-1 text-[12.5px] text-muted">Height = kernel weight. The bell shape is the Gaussian itself, sampled on the pixel grid.</p>
    </div>
  )
}

export function KernelView({ kernel }: { kernel: KernelData }) {
  const [tab, setTab] = useState<'matrix' | 'heat' | 'surface'>('matrix')
  const K = kernel.matrix
  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <Segmented label="Kernel visualization" value={tab} onChange={setTab}
          options={[{ value: 'matrix', label: 'Matrix' }, { value: 'heat', label: 'Heatmap' }, { value: 'surface', label: '3D surface' }]} />
        <p className="mono text-[12.5px] text-muted">{kernel.size}×{kernel.size} · σx={kernel.sigma_x} · σy={kernel.sigma_y}</p>
      </div>
      {tab === 'matrix' && (
        <>
          <MatrixGrid values={K} format={(v) => weight(v, 5)} colorize caption="Gaussian kernel weights" maxNumeric={9}
            title={(v, r, c) => `K(${c - kernel.radius}, ${r - kernel.radius}) = ${v}`} />
          {kernel.size > 9 && <p className="mt-1 text-[12.5px] text-muted">Large kernel: numbers are hidden in cells; hover a cell to read its weight, or open the heatmap.</p>}
        </>
      )}
      {tab === 'heat' && <Heatmap K={K} />}
      {tab === 'surface' && <Surface K={K} />}
      <dl className="mono mt-4 grid grid-cols-2 gap-x-6 gap-y-1 text-[12.5px] sm:grid-cols-4">
        <div><dt className="text-muted">Σ weights</dt><dd>{kernel.sum.toFixed(12)}</dd></div>
        <div><dt className="text-muted">Σ before normalising</dt><dd>{kernel.raw_sum_before_normalisation.toFixed(6)}</dd></div>
        <div><dt className="text-muted">Centre weight</dt><dd>{kernel.center_weight.toFixed(6)}</dd></div>
        <div><dt className="text-muted">Bell inside window ≈</dt><dd>{(kernel.continuous_mass_inside_window_approx * 100).toFixed(2)}%</dd></div>
      </dl>
      {kernel.continuous_mass_inside_window_approx < 0.99 && (
        <div className="mt-3"><Banner kind="warn">
          This window captures only ≈{(kernel.continuous_mass_inside_window_approx * 100).toFixed(1)}% of an ideal Gaussian with these σ values
          (an approximation using the error function). The bell is cut off, so the blur is weaker than σ suggests. Increase the kernel size or lower σ.
        </Banner></div>
      )}
    </div>
  )
}

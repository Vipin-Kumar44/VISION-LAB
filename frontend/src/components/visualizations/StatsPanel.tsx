import { fixed, ms } from '../../utils/format'
import { Banner } from '../common/ui'
import type { ChangeAnalysis } from '../../types/api'

function Tile({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-[3px] border border-rule bg-ivory px-3.5 py-3">
      <div className="eyebrow">{label}</div>
      <div className="mono mt-1 text-[22px] leading-none">{value}</div>
      {hint && <div className="mt-1.5 text-[12px] leading-snug text-muted">{hint}</div>}
    </div>
  )
}

export function StatsPanel({ a, timeMs, compact }: { a: ChangeAnalysis; timeMs: number; compact?: boolean }) {
  const d = a.difference
  return (
    <div className="space-y-5">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Tile label="Mean abs. difference" value={fixed(d.mean_abs_difference, 3)} hint="average |original − output| per value, 0-255" />
        <Tile label="Smoothness" value={a.sharpness.edge_energy_ratio === null ? '-' : `${(a.sharpness.edge_energy_ratio * 100).toFixed(1)}%`} hint="edge energy kept (lower = smoother)" />
        <Tile label="SSIM vs original" value={fixed(d.ssim, 4)} hint="1 = identical structure" />
        <Tile label="Time" value={ms(timeMs)} hint="padding + convolution + rounding" />
      </div>
      {!compact && (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Tile label="RMSE" value={fixed(d.rmse, 3)} />
            <Tile label="PSNR vs original" value={d.psnr_db === null ? '∞ (identical)' : `${d.psnr_db.toFixed(2)} dB`} />
            <Tile label="Max abs. difference" value={fixed(d.max_abs_difference, 0)} />
            <Tile label="Pixels changed" value={`${(d.changed_pixel_fraction * 100).toFixed(1)}%`} />
          </div>
          <Banner kind="note"><strong>Reference image:</strong> the {d.reference}. {d.interpretation} SSIM uses a {d.ssim_window}×{d.ssim_window} window.</Banner>
          <div className="overflow-x-auto">
            <p className="eyebrow mb-1.5">Intensity statistics, calculated {a.stats_basis}</p>
            <table className="data">
              <thead><tr><th>Channel</th><th>Mean in</th><th>Mean out</th><th>Std in</th><th>Std out</th><th>Min in/out</th><th>Max in/out</th></tr></thead>
              <tbody>
                {a.stats_input.map((s, i) => {
                  const o = a.stats_output[i]
                  return (
                    <tr key={s.channel}>
                      <td className="font-sans font-semibold">{s.channel}</td>
                      <td>{fixed(s.mean, 3)}</td><td>{fixed(o.mean, 3)}</td>
                      <td>{fixed(s.std, 3)}</td><td>{fixed(o.std, 3)}</td>
                      <td>{s.min} / {o.min}</td><td>{s.max} / {o.max}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
            <p className="mt-2 text-[12.5px] text-muted">
              Mean stays nearly constant because the kernel weights sum to 1; the standard deviation drops because averaging removes variation.
              Edge energy = {a.sharpness.definition}: {fixed(a.sharpness.edge_energy_input, 3)} → {fixed(a.sharpness.edge_energy_output, 3)}.
            </p>
          </div>
        </>
      )}
    </div>
  )
}

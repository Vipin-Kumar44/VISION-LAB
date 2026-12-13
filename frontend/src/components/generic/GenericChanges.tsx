import { Banner } from '../common/ui'
import { HistogramChart } from '../visualizations/HistogramChart'
import { fixed, ms } from '../../utils/format'
import type { GenericResult } from '../../types/api'

function Tile({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-[3px] border border-rule bg-ivory px-3.5 py-3">
      <div className="eyebrow">{label}</div>
      <div className="mono mt-1 text-[22px] leading-none">{value}</div>
      {hint && <div className="mt-1.5 text-[12px] leading-snug text-muted">{hint}</div>}
    </div>
  )
}

export function GenericChanges({ result, compact }: { result: GenericResult; compact?: boolean }) {
  const a = result.change_analysis, d = a.difference
  const sameChannels = a.histogram_input.length === a.histogram_output.length
  return (
    <div className="space-y-5">
      {d ? (
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <Tile label="Mean abs. difference" value={fixed(d.mean_abs_difference, 3)} hint="average |original − output|, 0-255" />
          <Tile label="SSIM vs original" value={fixed(d.ssim, 4)} hint="1 = identical structure" />
          <Tile label="PSNR vs original" value={d.psnr_db === null ? '∞' : `${d.psnr_db.toFixed(2)} dB`} />
          <Tile label="Time" value={ms(result.processing_time_ms)} hint="backend compute" />
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <Tile label="Time" value={ms(result.processing_time_ms)} hint="backend compute" />
          <Tile label="Output size" value={`${result.output_metadata.width}×${result.output_metadata.height}`} hint={`input ${result.input_metadata.width}×${result.input_metadata.height}`} />
        </div>
      )}
      {!d && <Banner kind="note">Pairwise comparison metrics (SSIM, PSNR, difference image) are not shown because {a.same_size ? 'they would not be meaningful for this algorithm - its output is not a modified copy of the input.' : 'the output has a different size from the input.'}</Banner>}
      {d && !compact && (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Tile label="RMSE" value={fixed(d.rmse, 3)} /><Tile label="Max abs. difference" value={fixed(d.max_abs_difference, 0)} />
            <Tile label="Pixels changed" value={`${(d.changed_pixel_fraction * 100).toFixed(1)}%`} /><Tile label="SSIM window" value={`${d.ssim_window}×${d.ssim_window}`} />
          </div>
          <Banner kind="note"><strong>Reference:</strong> the {d.reference}; compared on {d.basis}.</Banner>
        </>
      )}
      {!compact && (
        <div className="overflow-x-auto">
          <p className="eyebrow mb-1.5">Intensity statistics, calculated {a.stats_basis}</p>
          <table className="data">
            <thead><tr><th>Image</th><th>Channel</th><th>Mean</th><th>Std</th><th>Min</th><th>Max</th></tr></thead>
            <tbody>
              {([['input', a.stats_input], ['output', a.stats_output]] as const).flatMap(([n, rows]) => rows.map((s) => (
                <tr key={n + s.channel}><td className="font-sans font-semibold">{n}</td><td>{s.channel}</td><td>{fixed(s.mean, 3)}</td><td>{fixed(s.std, 3)}</td><td>{s.min}</td><td>{s.max}</td></tr>
              )))}
            </tbody>
          </table>
        </div>
      )}
      <div>
        <h3 className="mb-2 font-display text-[20px]">Histogram comparison</h3>
        {sameChannels
          ? <HistogramChart input={a.histogram_input} output={a.histogram_output} channels={a.channel_names_input} />
          : <><HistogramChart input={[a.histogram_input[0]]} output={[a.histogram_output[0]]} channels={[`${a.channel_names_input[0]} (input) vs ${a.channel_names_output[0]} (output)`]} />
            <p className="mt-1 text-[12.5px] text-muted">Input and output have different channel counts, so only the first channel of each is compared.</p></>}
      </div>
    </div>
  )
}

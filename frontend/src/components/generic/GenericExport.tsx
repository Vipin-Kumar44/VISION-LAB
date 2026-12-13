import { Download, FileJson, FileText, Save } from 'lucide-react'
import { useState } from 'react'
import { saveExperiment } from '../../services/savedExperiments'
import { buildGenericReport, download } from '../../utils/report'
import type { AlgorithmMeta, GenericInspect, GenericResult } from '../../types/api'

export function GenericExport({ algo, result, inspect }: { algo: AlgorithmMeta; result: GenericResult; inspect: GenericInspect | null }) {
  const [msg, setMsg] = useState<string | null>(null)
  const [name, setName] = useState(`${algo.name} experiment`)
  const rec = result.input_record
  const d = result.change_analysis.difference
  const stem = `${algo.id}_${rec.name}`
  async function save() {
    try {
      await saveExperiment({
        id: crypto.randomUUID(), name: name.trim() || algo.name, algorithm: algo.id, algorithmName: algo.name, params: result.parameters,
        imageRef: { kind: rec.kind, id: rec.id, name: rec.name, width: rec.width, height: rec.height },
        metrics: { mean_abs_difference: d?.mean_abs_difference ?? null, ssim: d?.ssim ?? null, processing_time_ms: result.processing_time_ms },
        createdAt: new Date().toISOString(),
      })
      setMsg('Saved in this browser (configuration only - no pixels are stored).')
    } catch (e) { setMsg(`Could not save: ${(e as Error).message}`) }
  }
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2">
        <a className="btn btn-primary btn-sm" href={result.images.output} download={`${stem}_output.png`}><Download size={14} aria-hidden /> Processed image</a>
        {result.images.difference && <a className="btn btn-quiet btn-sm" href={result.images.difference} download={`${stem}_difference.png`}><Download size={14} aria-hidden /> Difference image</a>}
        <button className="btn btn-quiet btn-sm" onClick={() => download(`${stem}_config.json`, JSON.stringify({ algorithm: algo.id, parameters: result.parameters, image: { kind: rec.kind, name: rec.name, width: rec.width, height: rec.height } }, null, 2), 'application/json')}>
          <FileJson size={14} aria-hidden /> Configuration (JSON)</button>
        <button className="btn btn-quiet btn-sm" onClick={() => download(`${stem}_report.md`, buildGenericReport(result, inspect, algo.name), 'text/markdown')}>
          <FileText size={14} aria-hidden /> Calculation report (Markdown)</button>
      </div>
      {result.stages.some((s) => s.image) && (
        <details className="text-[14px]"><summary className="cursor-pointer font-semibold">Download individual stage images</summary>
          <ul className="mt-2 flex flex-wrap gap-2">{result.stages.filter((s) => s.image).map((s) => (
            <li key={s.id}><a className="btn btn-quiet btn-sm" href={result.images[s.image!]} download={`${stem}_${s.id}.png`}><Download size={13} aria-hidden /> {s.title}</a></li>
          ))}</ul></details>
      )}
      <div className="flex flex-wrap items-end gap-2">
        <label className="text-[13px] font-semibold">Save this experiment
          <input value={name} onChange={(e) => setName(e.target.value)} maxLength={80} className="mt-1 block w-72 max-w-full rounded-[3px] border border-rule bg-paper px-2.5 py-1.5 text-[14px] font-normal" />
        </label>
        <button className="btn btn-outline btn-sm" onClick={() => void save()}><Save size={14} aria-hidden /> Save</button>
      </div>
      {msg && <p className="text-[13px] text-muted" role="status">{msg}</p>}
    </div>
  )
}

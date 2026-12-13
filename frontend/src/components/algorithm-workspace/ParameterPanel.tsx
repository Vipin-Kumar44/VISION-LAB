import { useEffect, useRef, useState } from 'react'
import { api, imageUrl } from '../../services/api'
import { cn } from '../../utils/cn'
import { Hint, Slider, Switch } from '../common/ui'
import type { ImageRecord, ParamDef, Params } from '../../types/api'

interface Props { defs: ParamDef[]; params: Params; onChange: (patch: Params, immediate?: boolean) => void }

/** Schema-driven controls: the algorithm's parameter definitions fully describe the UI. */
export function ParameterPanel({ defs, params, onChange }: Props) {
  return (
    <div className="space-y-5">
      {defs.map((d) => {
        const disabled = !!d.disabled_when && params[d.disabled_when] === true
        // when σy is linked it mirrors σx, so show that effective value
        const shown = disabled && d.id === 'sigma_y' ? params.sigma_x : params[d.id]
        const id = `p-${d.id}`
        return (
          <div key={d.id} className={cn(disabled && 'opacity-60')}>
            <div className="mb-1 flex items-center justify-between gap-2">
              <label htmlFor={id} className="text-[14px] font-semibold">{d.label} <Hint text={d.description} /></label>
              {d.type !== 'select' && d.type !== 'boolean' && d.type !== 'image' && <span className="mono text-[13px]" aria-hidden>{String(shown)}</span>}
            </div>
            {(d.type === 'integer' || d.type === 'number') && (
              <div className="flex items-center gap-3">
                <div className="flex-1">
                  <Slider label={d.label} value={Number(shown)} min={d.min ?? 0} max={d.max ?? 1} step={d.step ?? 1} disabled={disabled}
                    onChange={(v) => onChange({ [d.id]: d.type === 'integer' ? Math.round(v) : Math.round(v * 100) / 100 })} />
                </div>
                <input id={id} type="number" inputMode="decimal" className="mono w-[4.6rem] rounded-[3px] border border-rule bg-paper px-2 py-1 text-[13px]"
                  min={d.min ?? undefined} max={d.max ?? undefined} step={d.step ?? 1} disabled={disabled} value={Number(shown)}
                  onChange={(e) => {
                    let v = parseFloat(e.target.value)
                    if (Number.isNaN(v)) return
                    v = Math.min(d.max ?? v, Math.max(d.min ?? v, v))
                    if (d.odd_only && Math.round(v) % 2 === 0) v += 1
                    if (d.max !== null && d.max !== undefined && v > d.max) v = d.max
                    onChange({ [d.id]: d.type === 'integer' ? Math.round(v) : v })
                  }} />
              </div>
            )}
            {d.type === 'select' && (
              <select id={id} value={String(params[d.id])} onChange={(e) => onChange({ [d.id]: e.target.value }, true)}
                className="w-full rounded-[3px] border border-rule bg-paper px-2.5 py-1.5 text-[14px]">
                {d.options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
              </select>
            )}
            {d.type === 'image' && <ImageChooser id={id} value={String(params[d.id] ?? '')} onChange={(v) => onChange({ [d.id]: v }, true)} />}
            {d.type === 'boolean' && (
              <div className="flex items-center gap-3">
                <Switch label={d.label} checked={Boolean(params[d.id])} onChange={(v) => {
                  // un-linking sigma starts σy at the current σx so nothing jumps
                  onChange(d.id === 'link_sigma' && !v ? { link_sigma: false, sigma_y: Number(params.sigma_x) } : { [d.id]: v }, true)
                }} />
                <span className="text-[13px] text-muted">{params[d.id] ? 'On' : 'Off'}</span>
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}

/** Choose a second image: a built-in sample, an upload, or '' = the clearly-labelled simulated overlapping view. */
function ImageChooser({ id, value, onChange }: { id: string; value: string; onChange: (v: string) => void }) {
  const [samples, setSamples] = useState<ImageRecord[]>([])
  const [uploaded, setUploaded] = useState<{ id: string; name: string }[]>([])
  const [error, setError] = useState('')
  const file = useRef<HTMLInputElement>(null)
  useEffect(() => { api.samples().then((s) => setSamples(s)).catch(() => setSamples([])) }, [])
  return (
    <div className="space-y-2">
      <select id={id} value={value} onChange={(e) => onChange(e.target.value)} className="w-full rounded-[3px] border border-rule bg-paper px-2.5 py-1.5 text-[14px]">
        <option value="">Simulated overlapping view (default)</option>
        {uploaded.map((u) => <option key={u.id} value={u.id}>Uploaded: {u.name}</option>)}
        {samples.map((s) => <option key={s.id} value={s.id}>Sample: {s.name || s.id}</option>)}
      </select>
      <div className="flex items-center gap-3">
        <button type="button" className="rounded-[3px] border border-rule bg-paper px-2.5 py-1 text-[13px] hover:bg-ivory" onClick={() => file.current?.click()}>Upload second image…</button>
        <input ref={file} type="file" accept="image/png,image/jpeg,image/webp,image/bmp" className="hidden" aria-label="Upload second image"
          onChange={async (e) => {
            const f = e.target.files?.[0]; e.target.value = ''
            if (!f) return
            try { setError(''); const rec = await api.upload(f); setUploaded((u) => [...u, { id: rec.id, name: f.name }]); onChange(rec.id) }
            catch (err) { setError(err instanceof Error ? err.message : 'Upload failed') }
          }} />
        {value && <img src={imageUrl(value)} alt="Second image preview" className="h-10 w-10 rounded-[3px] border border-rule object-cover" />}
      </div>
      {error && <p role="alert" className="text-[13px] text-terracotta">{error}</p>}
      {!value && <p className="text-[12.5px] text-muted">Simulated: view B is cut from your own image, so the true transform is known and can be scored.</p>}
    </div>
  )
}

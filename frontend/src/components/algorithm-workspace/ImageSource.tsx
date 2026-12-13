import { ImagePlus, Loader2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { api, imageUrl } from '../../services/api'
import { bytes } from '../../utils/format'
import { cn } from '../../utils/cn'
import { Banner } from '../common/ui'
import type { ImageRecord } from '../../types/api'

export function ImageSource({ image, onPick }: { image: ImageRecord | null; onPick: (r: ImageRecord) => void }) {
  const [samples, setSamples] = useState<ImageRecord[]>([])
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [drag, setDrag] = useState(false)
  const input = useRef<HTMLInputElement>(null)

  useEffect(() => { api.samples().then(setSamples).catch((e) => setErr(e.message)) }, [])

  async function upload(file: File | undefined | null) {
    if (!file) return
    setBusy(true); setErr(null)
    try { onPick(await api.upload(file)) } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }

  return (
    <div className="space-y-4">
      <div
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); void upload(e.dataTransfer.files[0]) }}
        className={cn('rounded-[3px] border border-dashed px-4 py-5 text-center transition-colors', drag ? 'border-ember bg-wash' : 'border-charcoal/40 bg-ivory')}>
        <input ref={input} type="file" accept="image/png,image/jpeg,image/bmp,image/webp" className="sr-only" aria-label="Upload an image"
          onChange={(e) => { void upload(e.target.files?.[0]); e.target.value = '' }} />
        <button type="button" className="btn btn-outline btn-sm" onClick={() => input.current?.click()} disabled={busy}>
          {busy ? <Loader2 size={15} className="animate-spin" aria-hidden /> : <ImagePlus size={15} aria-hidden />} Upload an image
        </button>
        <p className="mt-2 text-[12.5px] text-muted">or drop one here · PNG, JPEG, BMP, WEBP · up to 10 MB / 3 megapixels. Stays on this machine's backend; deleted after an hour.</p>
      </div>
      {err && <Banner kind="error">{err}</Banner>}

      <div>
        <p className="eyebrow mb-1.5">Sample images</p>
        <ul className="grid grid-cols-3 gap-2">
          {samples.map((s) => (
            <li key={s.id}>
              <button type="button" onClick={() => onPick(s)} aria-pressed={image?.id === s.id} title={s.name}
                className={cn('block w-full overflow-hidden rounded-[2px] border-2 transition-colors', image?.id === s.id ? 'border-ember' : 'border-transparent hover:border-rule')}>
                <img src={imageUrl(s.id)} alt={`Sample: ${s.name}`} loading="lazy" className="aspect-square w-full object-cover" />
              </button>
              <span className="mt-0.5 block truncate text-center text-[11.5px] text-muted">{s.name}</span>
            </li>
          ))}
        </ul>
      </div>

      {image && (
        <dl className="mono grid grid-cols-2 gap-x-4 gap-y-1 rounded-[3px] bg-wash px-3 py-2.5 text-[12px]">
          <div><dt className="text-muted">size</dt><dd>{image.width}×{image.height} px</dd></div>
          <div><dt className="text-muted">channels</dt><dd>{image.channels === 1 ? '1 (gray)' : '3 (RGB)'}</dd></div>
          <div><dt className="text-muted">data type</dt><dd>{image.dtype}</dd></div>
          <div><dt className="text-muted">source</dt><dd>{image.source_format} · {image.bit_depth_source}-bit</dd></div>
          <div><dt className="text-muted">file size</dt><dd>{bytes(image.size_bytes)}</dd></div>
          <div><dt className="text-muted">pixels</dt><dd>{(image.width * image.height).toLocaleString()}</dd></div>
          {image.alpha_discarded && <div className="col-span-2 text-terracotta">Transparency was composited onto white.</div>}
        </dl>
      )}
    </div>
  )
}

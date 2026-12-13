import { Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Banner } from '../components/common/ui'
import { deleteExperiment, listExperiments, type SavedExperiment } from '../services/savedExperiments'
import { fixed } from '../utils/format'

export default function Saved() {
  const [items, setItems] = useState<SavedExperiment[] | null>(null)
  const refresh = () => listExperiments().then(setItems).catch(() => setItems([]))
  useEffect(() => { void refresh() }, [])
  return (
    <div className="mx-auto max-w-[1000px] px-5 py-12">
      <p className="eyebrow mb-2">Saved experiments</p>
      <h1 className="text-[44px]">Your configurations</h1>
      <p className="mt-3 max-w-2xl text-muted">Stored in this browser only (IndexedDB). A saved experiment keeps the algorithm, parameters and image reference - never pixel data. Sample images re-open automatically; uploaded images are temporary on the server, so you pick them again.</p>
      <div className="mt-8">
        {items === null && <p className="text-muted">Loading…</p>}
        {items?.length === 0 && <Banner kind="note">Nothing saved yet. Open a workspace in Experiment mode and use “Save this experiment”.</Banner>}
        <ul className="border-t border-charcoal">
          {items?.map((e) => (
            <li key={e.id} className="grid items-center gap-3 border-b border-rule py-4 md:grid-cols-[1.4fr_2fr_auto]">
              <div><p className="font-display text-[21px]">{e.name}</p><p className="mono text-[11.5px] text-muted">{new Date(e.createdAt).toLocaleString()}</p></div>
              <div className="mono text-[12.5px] text-muted">
                {e.algorithmName} · {e.imageRef.name} ({e.imageRef.kind}) · {Object.entries(e.params).map(([k, v]) => `${k}=${v}`).join(', ')}<br />
                {e.metrics.mean_abs_difference === null ? 'no pairwise metrics' : `MAD ${fixed(e.metrics.mean_abs_difference, 3)} · SSIM ${fixed(e.metrics.ssim, 4)}`}
              </div>
              <div className="flex gap-2">
                <Link className="btn btn-outline btn-sm" to={`/algorithm/${e.algorithm}?exp=${e.id}`}>Open</Link>
                <button className="btn btn-quiet btn-sm" aria-label={`Delete ${e.name}`} onClick={async () => { await deleteExperiment(e.id); void refresh() }}><Trash2 size={14} /></button>
              </div>
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

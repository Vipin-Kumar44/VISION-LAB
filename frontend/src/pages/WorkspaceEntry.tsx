import { Loader2 } from 'lucide-react'
import { lazy, Suspense, useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { Banner } from '../components/common/ui'
import { api } from '../services/api'
import type { AlgorithmMeta } from '../types/api'

const Gaussian = lazy(() => import('./Workspace'))
const Generic = lazy(() => import('./GenericWorkspace'))

/** Chooses the workspace for an algorithm: Gaussian Blur keeps its dedicated reference workspace. */
export default function WorkspaceEntry() {
  const { id = '' } = useParams()
  const [meta, setMeta] = useState<AlgorithmMeta | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => {
    let alive = true
    setMeta(null); setErr(null)
    api.algorithm(id).then((m) => { if (alive) { m.status === 'implemented' ? setMeta(m) : setErr(`${m.name} is planned and has no workspace yet.`) } }).catch((e) => alive && setErr((e as Error).message))
    return () => { alive = false }
  }, [id])
  if (err) return <div className="mx-auto max-w-3xl px-5 py-20"><Banner kind="error">{err}</Banner><p className="mt-4"><Link className="link" to="/explore">← Back to the algorithm library</Link></p></div>
  const loading = <div className="mx-auto flex max-w-3xl items-center gap-3 px-5 py-20 text-muted"><Loader2 className="animate-spin" size={18} aria-hidden /> Loading workspace…</div>
  if (!meta) return loading
  return <Suspense fallback={loading}>{(meta.content as { layout?: string }).layout === 'generic' ? <Generic meta={meta} /> : <Gaussian />}</Suspense>
}

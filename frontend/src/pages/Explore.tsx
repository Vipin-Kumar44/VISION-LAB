import { Search } from 'lucide-react'
import { useMemo } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Banner, Segmented } from '../components/common/ui'
import { useCatalog } from '../hooks/useCatalog'
import { cn } from '../utils/cn'
import type { AlgorithmMeta } from '../types/api'

export function filterAlgorithms(algos: AlgorithmMeta[], q: string, cat: string, status: string): AlgorithmMeta[] {
  const ql = q.trim().toLowerCase()
  return algos.filter((a) =>
    (!cat || a.category_id === cat) && (!status || a.status === status) &&
    (!ql || [a.name, a.summary, a.math_concept].some((t) => t.toLowerCase().includes(ql))))
}

export default function Explore() {
  const { algos, cats, error, loading } = useCatalog()
  const [sp, setSp] = useSearchParams()
  const q = sp.get('q') ?? '', cat = sp.get('cat') ?? '', status = sp.get('status') ?? ''
  const set = (k: string, v: string) => { const n = new URLSearchParams(sp); v ? n.set(k, v) : n.delete(k); setSp(n, { replace: true }) }
  const list = useMemo(() => filterAlgorithms(algos, q, cat, status), [algos, q, cat, status])

  return (
    <div className="mx-auto max-w-[1320px] px-5 py-12">
      <p className="eyebrow mb-2">Algorithm library</p>
      <h1 className="text-[44px]">Choose an algorithm, then bring an image.</h1>
      <p className="mt-3 max-w-2xl text-muted">Every algorithm opens its own workspace. Entries marked <span className="tag tag-planned">planned</span> are on the roadmap and cannot be opened yet.</p>

      {error && <div className="mt-6"><Banner kind="error">{error}</Banner></div>}

      <div className="mt-8 grid gap-10 lg:grid-cols-[250px_1fr]">
        <aside>
          <label className="relative block">
            <span className="sr-only">Search algorithms</span>
            <Search size={16} aria-hidden className="absolute left-3 top-1/2 -translate-y-1/2 text-muted" />
            <input type="search" value={q} onChange={(e) => set('q', e.target.value)} placeholder="Search e.g. blur, Fourier, Sobel"
              className="w-full rounded-[3px] border border-charcoal/50 bg-paper py-2 pl-9 pr-3 text-[14.5px]" />
          </label>
          <div className="mt-4"><Segmented label="Status filter" value={status || 'all'} onChange={(v) => set('status', v === 'all' ? '' : v)}
            options={[{ value: 'all', label: 'All' }, { value: 'implemented', label: 'Ready' }, { value: 'planned', label: 'Planned' }]} /></div>
          <ul className="mt-6 space-y-0.5 text-[14px]" aria-label="Categories">
            <li><button className={cn('w-full rounded-[2px] px-2 py-1.5 text-left', !cat ? 'bg-charcoal text-paper' : 'hover:bg-wash')} onClick={() => set('cat', '')}>All categories <span className="mono float-right text-[12px] opacity-70">{algos.length}</span></button></li>
            {cats.map((c) => (
              <li key={c.id}><button aria-pressed={cat === c.id} className={cn('w-full rounded-[2px] px-2 py-1.5 text-left', cat === c.id ? 'bg-charcoal text-paper' : 'hover:bg-wash')} onClick={() => set('cat', c.id)}>
                <span className="mono mr-2 text-[11px] opacity-60">{c.letter}</span>{c.name}<span className="mono float-right text-[12px] opacity-70">{c.count}</span></button></li>
            ))}
          </ul>
        </aside>

        <section aria-live="polite">
          <p className="mono mb-3 text-[12.5px] text-muted">{loading ? 'Loading…' : `${list.length} algorithm${list.length === 1 ? '' : 's'}`}</p>
          {!loading && list.length === 0 && <Banner kind="note">Nothing matches. Try a shorter search or clear the filters.</Banner>}
          <ul className="border-t border-charcoal">
            {list.map((a) => {
              const ready = a.status === 'implemented'
              const c = cats.find((x) => x.id === a.category_id)
              const row = (
                <div className={cn('grid gap-x-6 gap-y-1 border-b border-rule py-4 md:grid-cols-[1.2fr_2fr_auto]', ready ? 'hover:bg-wash' : 'opacity-70')}>
                  <div>
                    <h2 className="font-display text-[21px]">{a.name}</h2>
                    <p className="mono text-[11.5px] text-muted">{c?.name} · {a.difficulty}</p>
                  </div>
                  <div><p className="text-[14.5px]">{a.summary}</p><p className="mono mt-0.5 text-[12px] text-muted">{a.math_concept}</p></div>
                  <div className="md:text-right"><span className={cn('tag', ready ? 'tag-live' : 'tag-planned')}>{ready ? 'ready · open →' : 'planned'}</span></div>
                </div>
              )
              return <li key={a.id}>{ready ? <Link to={`/algorithm/${a.id}`} aria-label={`Open ${a.name} workspace`}>{row}</Link> : row}</li>
            })}
          </ul>
        </section>
      </div>
    </div>
  )
}

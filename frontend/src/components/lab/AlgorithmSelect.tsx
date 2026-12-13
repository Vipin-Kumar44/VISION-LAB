import type { AlgorithmMeta, Category } from '../../types/api'

/** Implemented algorithms grouped by category - planned ones are not offered. */
export function AlgorithmSelect({ algos, cats, value, onChange, label, id }: { algos: AlgorithmMeta[]; cats: Category[]; value: string; onChange: (id: string) => void; label: string; id?: string }) {
  return (
    <select id={id} aria-label={label} value={value} onChange={(e) => onChange(e.target.value)} className="w-full rounded-[3px] border border-rule bg-paper px-2.5 py-1.5 text-[14px]">
      {cats.map((c) => {
        const items = algos.filter((a) => a.category_id === c.id && a.status === 'implemented')
        return items.length ? <optgroup key={c.id} label={c.name}>{items.map((a) => <option key={a.id} value={a.id}>{a.name}</option>)}</optgroup> : null
      })}
    </select>
  )
}

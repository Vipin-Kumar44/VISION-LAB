import { ChevronDown } from 'lucide-react'
import { Equation } from '../mathematics/Equation'
import { Disclosure } from '../common/ui'
import type { AlgorithmMeta, Params } from '../../types/api'
import type { Mode } from '../../stores/workspace'

export function IntroPanel({ algo, mode, equation, onTry }: { algo: AlgorithmMeta; mode: Mode; equation?: string; onTry: (p: Params) => void }) {
  const c = algo.content
  return (
    <div className="space-y-6">
      <div className="grid gap-8 lg:grid-cols-[1.35fr_1fr]">
        <div className="space-y-4 text-[16px]">
          {c.tagline && <p className="font-display text-[22px] italic leading-snug text-terracotta">{c.tagline}</p>}
          <p><strong>What it does.</strong> {c.what}</p>
          <p><strong>Why it is used.</strong> {c.why}</p>
          <div>
            <p className="mb-1 font-semibold">How it works</p>
            <ol className="list-decimal space-y-1 pl-5 marker:font-mono marker:text-muted">{c.how?.map((h) => <li key={h}>{h}</li>)}</ol>
          </div>
        </div>
        <aside className="space-y-4 border-l border-rule pl-0 lg:pl-8">
          <div>
            <p className="eyebrow mb-1">Mathematical foundation</p>
            {equation ? <Equation tex={equation} /> : <p className="mono text-[14px]">{algo.math_concept}</p>}
          </div>
          <div>
            <p className="eyebrow mb-1">Where it is used</p>
            <ul className="list-disc space-y-0.5 pl-5 text-[14.5px]">{algo.applications.map((a) => <li key={a}>{a}</li>)}</ul>
          </div>
          <dl className="mono grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-[12.5px]">
            <dt className="text-muted">input</dt><dd>{algo.input_types.join(', ')}</dd>
            <dt className="text-muted">output</dt><dd>same size and type as the input</dd>
            <dt className="text-muted">parameters</dt><dd>{algo.params.filter((p) => p.type !== 'boolean').map((p) => p.label).join(', ')}</dd>
          </dl>
        </aside>
      </div>

      <details className="group rounded-[3px] border border-rule bg-ivory" open={mode === 'experiment' ? false : undefined}>
        <summary className="flex cursor-pointer list-none items-center justify-between px-4 py-3 text-[15px] font-semibold">
          Deeper technical explanation <ChevronDown size={16} aria-hidden className="transition-transform group-open:rotate-180" />
        </summary>
        <div className="space-y-3 border-t border-rule px-4 py-4 text-[15px]">
          {c.deep?.map((p) => <p key={p}>{p}</p>)}
          {c.limitations && <p className="text-muted"><strong>Limitation.</strong> {c.limitations}</p>}
        </div>
      </details>

      {mode === 'learn' && (
        <div className="grid gap-6 lg:grid-cols-2">
          <div>
            <p className="eyebrow mb-2">Guided experiments - one click sets the parameters</p>
            <ul className="space-y-2">
              {c.lessons?.map((l) => (
                <li key={l.title} className="rounded-[3px] border border-rule bg-paper p-3">
                  <div className="flex items-start justify-between gap-3">
                    <div><p className="font-semibold">{l.title}</p><p className="text-[13.5px] text-muted">{l.text}</p></div>
                    <button className="btn btn-outline btn-sm shrink-0" onClick={() => onTry(l.params)}>Try it</button>
                  </div>
                </li>
              ))}
            </ul>
          </div>
          <div className="space-y-5">
            <div>
              <p className="eyebrow mb-2">Terminology</p>
              <dl className="space-y-1.5 text-[14.5px]">{c.terminology?.map((t) => <div key={t.term}><dt className="inline font-semibold">{t.term}. </dt><dd className="inline">{t.definition}</dd></div>)}</dl>
            </div>
            <div>
              <p className="eyebrow mb-2">Concept checks</p>
              <ul className="space-y-2">
                {c.checks?.map((q) => (
                  <li key={q.q}><details className="rounded-[3px] border border-rule bg-paper px-3 py-2">
                    <summary className="cursor-pointer text-[14.5px] font-medium">{q.q}</summary>
                    <p className="mt-1.5 text-[14px] text-muted">{q.a}</p>
                  </details></li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
export { Disclosure }

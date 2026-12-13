import katex from 'katex'
import { useMemo } from 'react'

/** Renders a LaTeX string produced by the backend (equations are data, not hard-coded UI). */
export function Equation({ tex, block = true, label }: { tex: string; block?: boolean; label?: string }) {
  const html = useMemo(() => katex.renderToString(tex, { displayMode: block, throwOnError: false, output: 'html' }), [tex, block])
  return <div className={block ? 'my-2 overflow-x-auto py-1' : 'inline'} aria-label={label ?? tex} role="math" dangerouslySetInnerHTML={{ __html: html }} />
}

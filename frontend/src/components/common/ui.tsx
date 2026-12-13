import * as RTooltip from '@radix-ui/react-tooltip'
import * as RSlider from '@radix-ui/react-slider'
import * as RSwitch from '@radix-ui/react-switch'
import { ChevronDown, Info } from 'lucide-react'
import { useId, useState, type ReactNode } from 'react'
import { cn } from '../../utils/cn'

/** Tooltip for technical controls. Keyboard-focusable trigger. */
export function Hint({ text, children }: { text: string; children?: ReactNode }) {
  return (
    <RTooltip.Provider delayDuration={150}>
      <RTooltip.Root>
        <RTooltip.Trigger asChild>
          {children ?? (
            <button type="button" aria-label={`Help: ${text}`} className="inline-flex text-muted hover:text-charcoal align-middle">
              <Info size={14} aria-hidden />
            </button>
          )}
        </RTooltip.Trigger>
        <RTooltip.Portal>
          <RTooltip.Content sideOffset={6} className="z-50 max-w-xs rounded-[3px] bg-charcoal px-3 py-2 text-[13px] leading-snug text-paper shadow-md">
            {text}
            <RTooltip.Arrow className="fill-charcoal" />
          </RTooltip.Content>
        </RTooltip.Portal>
      </RTooltip.Root>
    </RTooltip.Provider>
  )
}

export function Slider(props: {
  value: number; min: number; max: number; step: number; onChange: (v: number) => void; label: string; disabled?: boolean
}) {
  return (
    <RSlider.Root
      className={cn('relative flex h-5 w-full touch-none select-none items-center', props.disabled && 'opacity-40')}
      value={[props.value]} min={props.min} max={props.max} step={props.step} disabled={props.disabled}
      onValueChange={([v]) => props.onChange(v)}
    >
      <RSlider.Track className="relative h-[3px] grow rounded-full bg-rule">
        <RSlider.Range className="absolute h-full rounded-full bg-ember" />
      </RSlider.Track>
      <RSlider.Thumb aria-label={props.label}
        className="block h-4 w-4 rounded-full border-2 border-ember bg-paper shadow-sm hover:bg-wash focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ember" />
    </RSlider.Root>
  )
}

export function Switch({ checked, onChange, label, disabled }: { checked: boolean; onChange: (v: boolean) => void; label: string; disabled?: boolean }) {
  return (
    <RSwitch.Root checked={checked} onCheckedChange={onChange} aria-label={label} disabled={disabled}
      className="relative h-5 w-9 shrink-0 rounded-full border border-charcoal/40 bg-wash transition-colors data-[state=checked]:border-ember data-[state=checked]:bg-ember disabled:opacity-40">
      <RSwitch.Thumb className="block h-3.5 w-3.5 translate-x-[2px] rounded-full bg-paper shadow transition-transform data-[state=checked]:translate-x-[17px]" />
    </RSwitch.Root>
  )
}

export function Segmented<T extends string>({ value, options, onChange, label }: {
  value: T; options: { value: T; label: ReactNode; title?: string }[]; onChange: (v: T) => void; label: string
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-[3px] border border-rule bg-paper p-0.5">
      {options.map((o) => (
        <button key={o.value} type="button" role="radio" aria-checked={value === o.value} title={o.title}
          onClick={() => onChange(o.value)}
          className={cn('rounded-[2px] px-3 py-1 text-[13px] font-medium transition-colors',
            value === o.value ? 'bg-charcoal text-paper' : 'text-muted hover:text-charcoal')}>
          {o.label}
        </button>
      ))}
    </div>
  )
}

/** Progressive disclosure: native, keyboard-accessible, controlled by an initial `open`. */
export function Disclosure({ title, kicker, defaultOpen = false, children, id }: {
  title: ReactNode; kicker?: string; defaultOpen?: boolean; children: ReactNode; id?: string
}) {
  const [open, setOpen] = useState(defaultOpen)
  const uid = useId()
  return (
    <section id={id} className="card scroll-mt-24">
      <button type="button" aria-expanded={open} aria-controls={uid} onClick={() => setOpen(!open)}
        className="flex w-full items-center justify-between gap-4 px-5 py-4 text-left">
        <span>
          {kicker && <span className="eyebrow block">{kicker}</span>}
          <span className="font-display text-[22px]">{title}</span>
        </span>
        <ChevronDown size={18} aria-hidden className={cn('shrink-0 text-muted transition-transform', open && 'rotate-180')} />
      </button>
      {open && <div id={uid} className="border-t border-rule px-5 pb-5 pt-4">{children}</div>}
    </section>
  )
}

export function Section({ id, kicker, title, children, aside }: {
  id?: string; kicker?: string; title: ReactNode; children: ReactNode; aside?: ReactNode
}) {
  return (
    <section id={id} className="card scroll-mt-24 p-5 sm:p-6">
      <header className="mb-4 flex flex-wrap items-end justify-between gap-3">
        <div>
          {kicker && <p className="eyebrow">{kicker}</p>}
          <h2 className="font-display text-[26px]">{title}</h2>
        </div>
        {aside}
      </header>
      {children}
    </section>
  )
}

export function Banner({ kind, children }: { kind: 'error' | 'note' | 'warn'; children: ReactNode }) {
  const styles = {
    error: 'border-terracotta bg-[#f6e3da] text-[#6d2b19]',
    warn: 'border-olive bg-[#f3eed9] text-[#5b5326]',
    note: 'border-rule bg-wash text-muted',
  }[kind]
  return <div role={kind === 'error' ? 'alert' : 'note'} className={cn('rounded-[3px] border-l-4 px-4 py-3 text-[14px] leading-relaxed', styles)}>{children}</div>
}

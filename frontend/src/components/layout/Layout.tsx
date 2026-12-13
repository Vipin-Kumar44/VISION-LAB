import { Menu, X } from 'lucide-react'
import { useState } from 'react'
import { Link, NavLink, Outlet, ScrollRestoration } from 'react-router-dom'
import { cn } from '../../utils/cn'

export function Mark({ size = 26 }: { size?: number }) {
  // 3×3 pixel grid with the centre pixel highlighted: the kernel's "current pixel"
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden>
      <g fill="#292b28"><rect x="2" y="2" width="6" height="6" /><rect x="9" y="2" width="6" height="6" opacity=".55" /><rect x="16" y="2" width="6" height="6" opacity=".25" />
        <rect x="2" y="9" width="6" height="6" opacity=".55" /><rect x="16" y="9" width="6" height="6" opacity=".55" />
        <rect x="2" y="16" width="6" height="6" opacity=".25" /><rect x="9" y="16" width="6" height="6" opacity=".55" /><rect x="16" y="16" width="6" height="6" /></g>
      <rect x="9" y="9" width="6" height="6" fill="#c96b42" />
    </svg>
  )
}

const NAV = [
  { to: '/explore', label: 'Explore algorithms' },
  { to: '/lab', label: 'Experiment Lab' },
  { to: '/saved', label: 'Saved' },
  { to: '/docs', label: 'Documentation' },
]

export function Header() {
  const [open, setOpen] = useState(false)
  const link = ({ isActive }: { isActive: boolean }) =>
    cn('border-b-2 py-1 text-[14.5px] font-medium transition-colors', isActive ? 'border-ember text-charcoal' : 'border-transparent text-muted hover:text-charcoal')
  return (
    <header className="sticky top-0 z-40 border-b border-rule bg-ivory/95 backdrop-blur-sm">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-3 focus:z-50 focus:bg-paper focus:px-3 focus:py-2">Skip to content</a>
      <div className="mx-auto flex h-14 max-w-[1320px] items-center justify-between px-5">
        <Link to="/" className="flex items-center gap-2.5" aria-label="VisionLab home">
          <Mark /><span className="font-display text-[22px] tracking-tight">VisionLab</span>
        </Link>
        <nav className="hidden items-center gap-7 md:flex" aria-label="Main">
          {NAV.map((n) => <NavLink key={n.to} to={n.to} className={link}>{n.label}</NavLink>)}
        </nav>
        <button className="md:hidden btn btn-quiet btn-sm" aria-label="Menu" aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? <X size={18} /> : <Menu size={18} />}
        </button>
      </div>
      {open && (
        <nav className="border-t border-rule bg-ivory px-5 py-3 md:hidden" aria-label="Main mobile">
          {NAV.map((n) => <NavLink key={n.to} to={n.to} onClick={() => setOpen(false)} className={({ isActive }) => cn('block py-2 text-[15px]', isActive ? 'font-semibold text-terracotta' : '')}>{n.label}</NavLink>)}
        </nav>
      )}
    </header>
  )
}

export function Footer() {
  return (
    <footer className="mt-24 border-t border-rule bg-wash">
      <div className="mx-auto grid max-w-[1320px] gap-10 px-5 py-12 md:grid-cols-[1.4fr_1fr_1fr_1fr]">
        <div>
          <div className="flex items-center gap-2.5"><Mark /><span className="font-display text-[22px]">VisionLab</span></div>
          <p className="mt-3 max-w-xs text-[14px] text-muted">An interactive laboratory for understanding how computers see. Every number on screen is computed from your image.</p>
        </div>
        <div><p className="eyebrow mb-2">Product</p><ul className="space-y-1.5 text-[14px]">
          <li><Link className="link" to="/explore">Algorithm library</Link></li><li><Link className="link" to="/algorithm/gaussian_blur">Gaussian Blur workspace</Link></li>
          <li><Link className="link" to="/lab">Experiment Lab</Link></li><li><Link className="link" to="/saved">Saved experiments</Link></li></ul></div>
        <div><p className="eyebrow mb-2">Documentation</p><ul className="space-y-1.5 text-[14px]">
          <li><Link className="link" to="/docs#correctness">Scientific correctness</Link></li><li><Link className="link" to="/docs#architecture">Architecture</Link></li>
          <li><Link className="link" to="/docs#status">What is implemented</Link></li></ul></div>
        <div><p className="eyebrow mb-2">Technology</p><p className="mono text-[12.5px] leading-6 text-muted">Python 3.11 · FastAPI<br />NumPy · SciPy · OpenCV<br />React · TypeScript · Vite<br />Tailwind CSS</p></div>
      </div>
    </footer>
  )
}

export function Layout() {
  return (
    <div className="flex min-h-screen flex-col">
      <Header />
      <main id="main" className="flex-1"><Outlet /></main>
      <Footer />
      <ScrollRestoration />
    </div>
  )
}

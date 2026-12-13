import { ArrowUpRight, BookOpenText, FilePlus2, LayoutDashboard, MessageSquareText, Scale } from 'lucide-react'
import { useEffect, useRef } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { useWorkspace } from '../../context/workspace'

const navItems = [
  { to: '/', label: 'Overview', short: 'Overview', icon: LayoutDashboard },
  { to: '/documents', label: 'Document library', short: 'Library', icon: BookOpenText },
  { to: '/upload', label: 'Add document', short: 'Add', icon: FilePlus2 },
  { to: '/chat', label: 'Document chat', short: 'Chat', icon: MessageSquareText },
]

export function AppLayout() {
  const { connection, readiness } = useWorkspace()
  const { pathname } = useLocation()
  const main = useRef<HTMLElement>(null)
  const previousPath = useRef(pathname)
  const page = navItems.find((item) => item.to === pathname)
  const label = page?.label || (pathname.startsWith('/documents/') ? 'Document details' : 'Page unavailable')
  const connectionLabel = connection.loading ? 'Checking backend' : connection.error ? 'Backend unavailable' : 'Backend connected'
  const connected = Boolean(connection.data)
  const ready = readiness.data?.status === 'ok'

  useEffect(() => {
    if (previousPath.current !== pathname) {
      main.current?.focus({ preventScroll: true })
      window.scrollTo(0, 0)
      previousPath.current = pathname
    }
    document.title = `${label} · Legal Gyaan AI`
  }, [label, pathname])

  return (
    <div className="app-shell">
      <a href="#main" className="skip-link">Skip to content</a>
      <aside className="sidebar">
        <Link to="/" className="brand" aria-label="Legal Gyaan AI overview">
          <span className="brand-icon"><Scale aria-hidden="true" size={21} strokeWidth={1.8} /></span>
          <span>Legal Gyaan <span className="brand-ai">AI</span></span>
        </Link>
        <nav aria-label="Main navigation" className="main-nav">
          {navItems.map(({ to, label: itemLabel, short, icon: Icon }) => (
            <NavLink key={to} to={to} end={to === '/'} aria-label={itemLabel}>
              <Icon size={19} aria-hidden="true" strokeWidth={1.8} />
              <span className="nav-full">{itemLabel}</span><span className="nav-short">{short}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-footer">
          <Link to="/#system-status"><span className={`status-dot ${ready ? 'dot-good' : connected ? 'dot-warn' : 'dot-idle'}`} />System status<ArrowUpRight size={14} aria-hidden="true" /></Link>
        </div>
      </aside>
      <div className="app-body">
        <header className="topbar">
          <p className="topbar-title"><span>Workspace</span><span aria-hidden="true" className="topbar-divider">/</span><strong>{label}</strong></p>
          <Link to="/#system-status" className={`connection-chip ${connected ? 'connection-live' : ''}`}>
            <span className={`status-dot ${connected ? 'dot-good' : connection.loading ? 'dot-idle' : 'dot-warn'}`} />
            {connectionLabel}
          </Link>
        </header>
        <main id="main" className="main-content" tabIndex={-1} ref={main}><Outlet /></main>
      </div>
    </div>
  )
}

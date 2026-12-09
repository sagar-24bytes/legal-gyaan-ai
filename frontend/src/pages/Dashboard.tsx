import { Activity, ArrowRight, ArrowUpRight, BookOpenText, CircleAlert, FilePlus2, MessageSquareText, RefreshCw } from 'lucide-react'
import { useEffect } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { documentApi } from '../api/documentApi'
import { EmptyState, ErrorNotice, Loading } from '../components/common/ui'
import { DocumentIcon } from '../components/documents/DocumentIcon'
import { useWorkspace } from '../context/workspace'
import { useResource } from '../hooks/useResource'
import { formatDate, nameOf, typeOf } from '../utils/documents'

const getRecent = (signal: AbortSignal) => documentApi.list(5, 0, signal)

export function Dashboard() {
  const { revision, refreshDocuments } = useWorkspace()
  const recent = useResource(getRecent, revision)
  const { hash } = useLocation()
  useEffect(() => {
    if (hash === '#system-status') document.getElementById('system-status')?.scrollIntoView()
  }, [hash])

  return (
    <div className="page dashboard">
      <section className="dashboard-hero" aria-labelledby="dashboard-title">
        <div>
          <h1 id="dashboard-title">Your legal workspace</h1>
          <p>Organize your documents and ask questions grounded in their sources.</p>
          <div className="hero-actions">
            <Link to="/upload" className="button button-hero"><FilePlus2 size={18} aria-hidden="true" />Add document</Link>
            <Link to="/chat" className="button button-hero-quiet"><MessageSquareText size={18} aria-hidden="true" />Open document chat<ArrowRight size={16} aria-hidden="true" /></Link>
          </div>
        </div>
      </section>
      <div className="dashboard-grid">
        <section className="card overview-card" aria-labelledby="overview-title">
          <span className="section-icon"><BookOpenText size={20} aria-hidden="true" /></span>
          <div className="overview-body">
            <h2 id="overview-title">Document library</h2>
            {recent.loading && <Loading label="Loading document count" />}
            {recent.data && <p className="document-total"><strong>{recent.data.total.toLocaleString()}</strong> {recent.data.total === 1 ? 'document' : 'documents'}</p>}
            {Boolean(recent.error) && <p className="muted">Document count unavailable</p>}
            <Link to="/documents" className="text-link">Browse library<ArrowRight size={15} aria-hidden="true" /></Link>
          </div>
        </section>
        <SystemStatus />
      </div>
      <section className="card recent-card" aria-labelledby="recent-title">
        <header className="card-heading"><div><h2 id="recent-title">Recent documents</h2><p>Latest additions to your library</p></div>
          <Link to="/documents" className="button button-secondary button-small">View library<ArrowUpRight size={15} aria-hidden="true" /></Link>
        </header>
        {recent.loading && <Loading label="Loading recent documents" rows={3} />}
        {Boolean(recent.error) && <div className="card-padding"><ErrorNotice error={recent.error} retry={refreshDocuments} /></div>}
        {recent.data && (recent.data.items.length ? (
          <ul className="recent-list">{recent.data.items.map((document) => (
            <li key={document.document_id}>
              <Link to={`/documents/${encodeURIComponent(document.document_id)}`}>
                <DocumentIcon type={document.source_type} />
                <div className="document-name"><strong>{nameOf(document)}</strong><span>{typeOf(document.source_type)}</span></div>
                <span className="recent-date">{formatDate(document.created_at)}</span>
                <ArrowRight size={17} aria-hidden="true" className="recent-arrow" />
              </Link>
            </li>
          ))}</ul>
        ) : <EmptyState title="No documents yet" action={<Link to="/upload" className="text-link">Add your first document<ArrowRight size={16} aria-hidden="true" /></Link>}>
          Upload a file, paste text, or import a webpage to get started.
        </EmptyState>)}
      </section>
    </div>
  )
}

function SystemStatus() {
  const { connection, readiness, refreshHealth } = useWorkspace()
  const services = readiness.data && [
    ['SQLite', readiness.data.database], ['Ollama', readiness.data.ollama],
    ['ChromaDB', readiness.data.chroma], ['Tesseract', readiness.data.tesseract],
  ] as const
  const readinessLabel = readiness.loading ? 'Checking' : readiness.error ? 'Unavailable' :
    readiness.data?.status === 'ok' ? 'Ready' : 'Degraded'
  return (
    <section id="system-status" className="card system-card" aria-labelledby="system-title">
      <div className="system-heading"><span className="section-icon"><Activity size={20} aria-hidden="true" /></span>
        <h2 id="system-title">System status</h2>
        <button className="icon-button" disabled={connection.loading || readiness.loading} aria-label="Refresh system status" title="Refresh system status" onClick={refreshHealth}>
          <RefreshCw size={17} aria-hidden="true" />
        </button>
      </div>
      <dl className="system-states">
        <div><dt>API connection</dt><dd className={connection.data ? 'status-good' : 'muted'}><span className={`status-dot ${connection.data ? 'dot-good' : 'dot-idle'}`} />{connection.loading ? 'Checking' : connection.error ? 'Unavailable' : 'Connected'}</dd></div>
        <div><dt>Readiness</dt><dd className={readinessLabel === 'Ready' ? 'status-good' : 'muted'}><span className={`status-dot ${readinessLabel === 'Ready' ? 'dot-good' : readinessLabel === 'Checking' ? 'dot-idle' : 'dot-warn'}`} />{readinessLabel}</dd></div>
      </dl>
      {services && <ul className="service-list" aria-label="Backend services">{services.map(([name, available]) => (
        <li key={name}><span className={`status-dot ${available ? 'dot-good' : 'dot-warn'}`} />{name}<span className="sr-only">{available ? ' available' : ' unavailable'}</span></li>
      ))}</ul>}
      {Boolean(connection.error) && <p className="system-note"><CircleAlert size={15} aria-hidden="true" />Check that FastAPI is running.</p>}
      {!connection.error && Boolean(readiness.error) && <p className="system-note"><CircleAlert size={15} aria-hidden="true" />The readiness check failed.</p>}
    </section>
  )
}

import { ArrowLeft, ArrowRight, FilePlus2, MessageSquareText, RefreshCw, Search, Trash2 } from 'lucide-react'
import { useCallback, useDeferredValue, useEffect, useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { documentApi } from '../api/documentApi'
import { EmptyState, ErrorNotice, Loading, PageHeading, SuccessNotice } from '../components/common/ui'
import { DeleteDialog } from '../components/documents/DeleteDialog'
import { DocumentIcon } from '../components/documents/DocumentIcon'
import { DownloadButton } from '../components/documents/DownloadButton'
import { useWorkspace } from '../context/workspace'
import { useResource } from '../hooks/useResource'
import type { DocumentMetadata } from '../types/api'
import { chatPath, formatDate, matchesDocument, nameOf, typeOf } from '../utils/documents'

const pageSize = 10

export function DocumentLibrary() {
  const { revision, refreshDocuments } = useWorkspace()
  const location = useLocation()
  const [query, setQuery] = useState('')
  const search = useDeferredValue(query.trim())
  const searching = Boolean(search)
  const [page, setPage] = useState(0)
  const [deleting, setDeleting] = useState<DocumentMetadata>()
  const [fileError, setFileError] = useState<unknown>()
  const [deleted, setDeleted] = useState<string | undefined>(location.state?.deleted)
  const loadPage = useCallback((signal: AbortSignal) => documentApi.list(pageSize, page * pageSize, signal), [page])
  const paginated = useResource(loadPage, revision, !searching)
  const fullLibrary = useResource(documentApi.all, revision, searching)
  const resource = searching ? fullLibrary : paginated
  const matches = fullLibrary.data?.filter((document) => matchesDocument(document, search))
  const total = searching ? matches?.length : paginated.data?.total
  const lastPage = Math.max(0, Math.ceil((total ?? 0) / pageSize) - 1)
  const items = searching ? matches?.slice(page * pageSize, (page + 1) * pageSize) : paginated.data?.items

  useEffect(() => {
    if (total !== undefined && page > lastPage) setPage(lastPage)
  }, [page, total, lastPage])

  function updateQuery(value: string) {
    setQuery(value)
    setPage(0)
  }

  return (
    <div className="page">
      <PageHeading title="Document library" description="Find and manage the documents in your workspace."
        action={<Link className="button button-primary" to="/upload"><FilePlus2 size={18} aria-hidden="true" />Add document</Link>} />
      {deleted && <SuccessNotice>{deleted} was deleted.</SuccessNotice>}
      {Boolean(fileError) && <ErrorNotice error={fileError} />}
      <section className="card library-card" aria-label="Documents">
        <div className="library-toolbar">
          <div className="search-field"><Search size={18} aria-hidden="true" />
            <input type="search" aria-label="Search documents" placeholder="Search documents…" value={query} onChange={(event) => updateQuery(event.target.value)} />
          </div>
          <button className="button button-secondary" onClick={() => { setFileError(undefined); refreshDocuments() }}><RefreshCw size={17} aria-hidden="true" />Refresh</button>
        </div>
        {resource.loading && <Loading label="Loading documents" rows={5} />}
        {Boolean(resource.error) && <div className="card-padding"><ErrorNotice error={resource.error} retry={refreshDocuments} /></div>}
        {!resource.loading && !resource.error && items && (items.length ? (
          <>
            <table className="document-table">
              <thead><tr><th scope="col">Document</th><th scope="col" className="column-type">Type</th><th scope="col" className="column-date">Added</th><th scope="col" className="column-status">Status</th><th scope="col" className="column-actions">Actions</th></tr></thead>
              <tbody>{items.map((document) => (
                <tr key={document.document_id}>
                  <th scope="row"><Link className="table-doc" to={`/documents/${encodeURIComponent(document.document_id)}`}>
                    <DocumentIcon type={document.source_type} />
                    <span className="document-name"><strong>{nameOf(document)}</strong>
                      <span className="mobile-doc-meta">{typeOf(document.source_type)}{formatDate(document.created_at) && ` · ${formatDate(document.created_at)}`}{` · ${document.status}`}</span>
                    </span>
                  </Link></th>
                  <td className="column-type">{typeOf(document.source_type)}</td>
                  <td className="column-date">{formatDate(document.created_at) || '—'}</td>
                  <td className="column-status"><span className={`document-status ${document.status === 'ready' ? 'status-good' : 'muted'}`}><span className={`status-dot ${document.status === 'ready' ? 'dot-good' : 'dot-idle'}`} />{document.status}</span></td>
                  <td className="column-actions"><div className="row-actions">
                    {document.status === 'ready' && <Link className="icon-button" aria-label={`Chat with ${nameOf(document)}`} title="Open document chat" to={chatPath(document.document_id)}><MessageSquareText size={17} aria-hidden="true" /></Link>}
                    <DownloadButton document={document} compact onError={setFileError} />
                    <button className="icon-button icon-danger" title="Delete document" aria-label={`Delete ${nameOf(document)}`} onClick={() => { setDeleted(undefined); setDeleting(document) }}><Trash2 size={17} aria-hidden="true" /></button>
                  </div></td>
                </tr>
              ))}</tbody>
            </table>
            <div className="pagination">
              <p role="status">{page * pageSize + 1}–{page * pageSize + items.length} of {total?.toLocaleString()}{searching ? ' matches' : ' documents'}</p>
              <div>
                <button className="button button-secondary button-small" disabled={page === 0} onClick={() => setPage(page - 1)}><ArrowLeft size={15} aria-hidden="true" />Previous</button>
                <button className="button button-secondary button-small" disabled={page >= lastPage} onClick={() => setPage(page + 1)}>Next<ArrowRight size={15} aria-hidden="true" /></button>
              </div>
            </div>
          </>
        ) : page <= lastPage && (searching
          ? <EmptyState title="No matching documents" action={<button className="button button-secondary" onClick={() => updateQuery('')}>Clear search</button>}>Try another title, filename, or document type.</EmptyState>
          : <EmptyState title="Your library is empty" action={<Link className="button button-primary" to="/upload">Add a document</Link>}>Add a file, pasted text, or a public webpage to begin.</EmptyState>))}
      </section>
      {deleting && <DeleteDialog document={deleting} close={() => setDeleting(undefined)} onDeleted={() => {
        setDeleted(nameOf(deleting))
        setDeleting(undefined)
      }} />}
    </div>
  )
}

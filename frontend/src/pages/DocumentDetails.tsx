import { ArrowLeft, ExternalLink, MessageSquareText, Trash2 } from 'lucide-react'
import { useCallback, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { documentApi } from '../api/documentApi'
import { ErrorNotice, Loading, PageHeading } from '../components/common/ui'
import { ContentPreview } from '../components/documents/ContentPreview'
import { DeleteDialog } from '../components/documents/DeleteDialog'
import { DocumentIcon } from '../components/documents/DocumentIcon'
import { DownloadButton } from '../components/documents/DownloadButton'
import { useWorkspace } from '../context/workspace'
import { useResource } from '../hooks/useResource'
import { chatPath, formatDate, nameOf, safeHttpUrl, typeOf } from '../utils/documents'

export function DocumentDetails() {
  const { id = '' } = useParams()
  return <Details key={id} id={id} />
}

function Details({ id }: { id: string }) {
  const navigate = useNavigate()
  const { revision, refreshDocuments } = useWorkspace()
  const load = useCallback((signal: AbortSignal) => documentApi.get(id, signal), [id])
  const { data, loading, error } = useResource(load, revision)
  const [fileError, setFileError] = useState<unknown>()
  const [deleting, setDeleting] = useState(false)
  const sourceUrl = safeHttpUrl(data?.url)

  return (
    <div className="page">
      <Link to="/documents" className="text-link back-link"><ArrowLeft size={16} aria-hidden="true" />Document library</Link>
      <PageHeading title={data ? nameOf(data) : 'Document details'} description="Source information and processing details." />
      {loading && <Loading label="Loading document details" rows={3} />}
      {Boolean(error) && <ErrorNotice error={error} retry={refreshDocuments} />}
      {Boolean(fileError) && <ErrorNotice error={fileError} />}
      {data && <section className="card details-card">
        <div className="details-top"><DocumentIcon type={data.source_type} /><h2>Document information</h2></div>
        <dl className="metadata-grid">
          <div><dt>Source name</dt><dd>{data.source_name}</dd></div>
          <div><dt>Type</dt><dd>{typeOf(data.source_type)}</dd></div>
          <div><dt>Status</dt><dd className="capitalize">{data.status}</dd></div>
          {formatDate(data.created_at) && <div><dt>Added</dt><dd>{formatDate(data.created_at)}</dd></div>}
          {data.num_pages !== null && <div><dt>Pages</dt><dd>{data.num_pages}</dd></div>}
          <div><dt>Indexed sections</dt><dd>{data.num_chunks}</dd></div>
          {sourceUrl && <div className="metadata-wide"><dt>Original webpage</dt><dd><a className="text-link" href={sourceUrl} target="_blank" rel="noreferrer">Open source<ExternalLink size={15} aria-hidden="true" /></a></dd></div>}
        </dl>
        {Boolean(data.warnings.length) && <div className="warnings"><h3>Processing notes</h3><ul>{data.warnings.map((warning, index) => <li key={index}>{warning}</li>)}</ul></div>}
        <div className="details-actions">
          {data.status === 'ready' && <Link className="button button-primary" to={chatPath(id)}><MessageSquareText size={17} aria-hidden="true" />Open chat</Link>}
          <DownloadButton document={data} onError={setFileError} />
          <button className="button button-secondary button-danger-quiet" onClick={() => setDeleting(true)}><Trash2 size={17} aria-hidden="true" />Delete</button>
        </div>
        {data.source_type === 'text' && data.status === 'ready' && (
          <ContentPreview
            documentId={id}
            openLabel="View Text"
            closeLabel="Hide Text"
          />
        )}
        {deleting && <DeleteDialog document={data} close={() => setDeleting(false)} onDeleted={() => navigate('/documents', { replace: true, state: { deleted: nameOf(data) } })} />}
      </section>}
    </div>
  )
}

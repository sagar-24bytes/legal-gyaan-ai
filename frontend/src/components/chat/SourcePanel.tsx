import { ExternalLink, FileSearch, PanelRightClose } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import type { Citation, DocumentMetadata } from '../../types/api'
import { nameOf, safeHttpUrl, typeOf } from '../../utils/documents'
import { ErrorNotice } from '../common/ui'
import { DocumentIcon } from '../documents/DocumentIcon'
import { DownloadButton } from '../documents/DownloadButton'

export function SourcePanel({ document, citations, selection, close }: {
  document: DocumentMetadata; citations: Citation[];
  selection?: { index?: number }; close: () => void
}) {
  const [fileError, setFileError] = useState<unknown>()
  const panel = useRef<HTMLElement>(null)
  const citationTarget = useRef<HTMLLIElement>(null)
  const sourceUrl = safeHttpUrl(document.url)

  useEffect(() => {
    if (!selection) return
    const element = selection.index === undefined ? panel.current : citationTarget.current
    element?.focus({ preventScroll: true })
    element?.scrollIntoView({ block: 'nearest' })
  }, [selection])

  return (
    <aside ref={panel} tabIndex={-1} className="card source-panel" aria-labelledby="sources-heading">
      <div className="source-panel-heading"><h2 id="sources-heading">Sources</h2>
        <button className="icon-button" aria-label="Hide sources panel" title="Hide sources panel" onClick={close}><PanelRightClose size={19} aria-hidden="true" /></button>
      </div>
      <div className="source-document">
        <div className="table-doc"><DocumentIcon type={document.source_type} /><div className="document-name">
          <Link to={`/documents/${encodeURIComponent(document.document_id)}`}><strong>{nameOf(document)}</strong></Link>
          <span>{typeOf(document.source_type)}{document.num_pages != null ? ` · ${document.num_pages} pages` : ''}</span>
        </div></div>
        <DownloadButton document={document} onError={setFileError} />
        {sourceUrl && <a className="text-link" href={sourceUrl} target="_blank" rel="noreferrer">Open original webpage<ExternalLink size={15} aria-hidden="true" /></a>}
        {Boolean(fileError) && <ErrorNotice error={fileError} />}
      </div>
      {citations.length ? <ol className="citations" aria-label="Citations for selected answer">
        {citations.map((citation, index) => {
          const url = safeHttpUrl(citation.url)
          const selected = selection?.index === index
          return <li key={`${citation.chunk_id}-${index}`} tabIndex={-1} ref={selected ? citationTarget : undefined} className={selected ? 'citation-selected' : undefined}>
            <div className="citation-heading"><span className="citation-index">{index + 1}</span><div className="document-name">
              <strong>{citation.title || citation.source_name}</strong>
              <span>{typeOf(citation.source_type)}{citation.page != null ? ` · Page ${citation.page}` : ''}</span>
            </div></div>
            <blockquote>{citation.quote}</blockquote>
            {url && <a className="text-link" href={url} target="_blank" rel="noreferrer">Open source<ExternalLink size={14} aria-hidden="true" /></a>}
          </li>
        })}
      </ol> : <div className="sources-empty"><FileSearch size={21} aria-hidden="true" /><p>Supporting quotes appear here when an answer includes citations.</p></div>}
    </aside>
  )
}

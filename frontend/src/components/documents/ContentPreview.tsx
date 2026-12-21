import { Eye, EyeOff, FileText } from 'lucide-react'
import { useCallback, useState } from 'react'
import { documentApi } from '../../api/documentApi'
import { useResource } from '../../hooks/useResource'
import { ErrorNotice, Loading } from '../common/ui'

interface ContentPreviewProps {
  documentId: string
  defaultOpen?: boolean
  openLabel?: string
  closeLabel?: string
}

export function ContentPreview({
  documentId,
  defaultOpen = false,
  openLabel = 'View Text',
  closeLabel = 'Hide Text',
}: ContentPreviewProps) {
  const [open, setOpen] = useState(defaultOpen)
  const [retryCount, setRetryCount] = useState(0)
  const load = useCallback((signal: AbortSignal) => documentApi.getContent(documentId, signal), [documentId])
  const { data, loading, error } = useResource(load, retryCount, open)

  return (
    <div className="content-preview-wrapper">
      <button
        type="button"
        className="button button-secondary"
        aria-expanded={open}
        onClick={() => setOpen((previous) => !previous)}
      >
        {open ? <EyeOff size={17} aria-hidden="true" /> : <Eye size={17} aria-hidden="true" />}
        {open ? closeLabel : openLabel}
      </button>

      {open && (
        <section className="card content-preview" aria-label="Uploaded text preview">
          <div className="content-preview-header">
            <span className="content-preview-title">
              <FileText size={16} aria-hidden="true" />
              <strong>Uploaded content preview</strong>
            </span>
            {data && (
              <span className="field-note">
                Read-only · {data.num_chunks} {data.num_chunks === 1 ? 'section' : 'sections'}
              </span>
            )}
          </div>
          {loading && <Loading label="Loading text preview…" rows={3} />}
          {Boolean(error) && (
            <ErrorNotice
              error={error}
              retry={() => setRetryCount((count) => count + 1)}
            />
          )}
          {data && !loading && !error && (
            <div className="content-preview-body" tabIndex={0} role="region" aria-label="Stored text content">
              {data.content}
            </div>
          )}
        </section>
      )}
    </div>
  )
}

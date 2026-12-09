import { Download, LoaderCircle } from 'lucide-react'
import { useRef, useState } from 'react'
import { documentApi } from '../../api/documentApi'
import type { DocumentMetadata } from '../../types/api'
import { hasFile, nameOf } from '../../utils/documents'

export function DownloadButton({ document, compact = false, onError }: {
  document: DocumentMetadata
  compact?: boolean
  onError: (error: unknown) => void
}) {
  const lock = useRef(false)
  const [busy, setBusy] = useState(false)
  if (!hasFile(document.source_type)) return null

  async function download() {
    if (lock.current) return
    lock.current = true
    onError(undefined)
    setBusy(true)
    try { await documentApi.download(document.document_id, document.source_name) }
    catch (error) { onError(error) }
    finally { lock.current = false; setBusy(false) }
  }

  const label = `Download ${nameOf(document)}`
  const Icon = busy ? LoaderCircle : Download
  return <button className={compact ? 'icon-button' : 'button button-secondary'} type="button"
    title={compact ? label : undefined} aria-label={compact ? label : undefined} disabled={busy} onClick={download}>
    <Icon aria-hidden="true" size={17} className={busy ? 'spin' : undefined} />
    {!compact && (busy ? 'Downloading…' : 'Download')}
  </button>
}

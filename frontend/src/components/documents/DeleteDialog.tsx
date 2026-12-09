import { useRef, useState } from 'react'
import { documentApi } from '../../api/documentApi'
import { useWorkspace } from '../../context/workspace'
import type { DocumentMetadata } from '../../types/api'
import { nameOf } from '../../utils/documents'
import { forgetConversation } from '../../utils/conversations'
import { ErrorNotice, Modal } from '../common/ui'

export function DeleteDialog({ document, close, onDeleted }: {
  document: DocumentMetadata; close: () => void; onDeleted: () => void
}) {
  const { refreshDocuments } = useWorkspace()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>()
  const lock = useRef(false)

  async function remove() {
    if (lock.current) return
    lock.current = true
    setBusy(true)
    setError(undefined)
    try {
      await documentApi.remove(document.document_id)
      forgetConversation(document.document_id)
      refreshDocuments()
      onDeleted()
    } catch (failure) {
      setError(failure)
    } finally {
      setBusy(false)
      lock.current = false
    }
  }

  return (
    <Modal title="Delete document?" close={close} busy={busy}>
      <p className="delete-copy"><strong>{nameOf(document)}</strong> will be removed from the library. This action is permanent.</p>
      {Boolean(error) && <ErrorNotice error={error} />}
      <div className="dialog-actions">
        <button className="button button-secondary" autoFocus disabled={busy} onClick={close}>Cancel</button>
        <button className="button button-danger" disabled={busy} onClick={remove}>{busy ? 'Deleting…' : 'Delete document'}</button>
      </div>
    </Modal>
  )
}

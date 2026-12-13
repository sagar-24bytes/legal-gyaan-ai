import { AlertCircle, CheckCircle2, FileX2, LoaderCircle, X } from 'lucide-react'
import { useEffect, useId, useRef, type ReactNode } from 'react'
import { errorMessage } from '../../api/apiClient'

export function PageHeading({ title, description, action }: { title: string; description: string; action?: ReactNode }) {
  return <div className="page-heading"><div><h1>{title}</h1><p>{description}</p></div>{action}</div>
}

export function ErrorNotice({ error, retry }: { error: unknown; retry?: () => void }) {
  return (
    <div role="alert" className="notice notice-error">
      <AlertCircle aria-hidden="true" size={19} />
      <p>{typeof error === 'string' ? error : errorMessage(error)}</p>
      {retry && <button className="button button-small button-secondary" onClick={retry}>Retry</button>}
    </div>
  )
}

export function SuccessNotice({ children }: { children: ReactNode }) {
  return <div className="notice notice-success" role="status"><CheckCircle2 aria-hidden="true" size={19} /><div>{children}</div></div>
}

export function EmptyState({ title, children, action }: { title: string; children: ReactNode; action?: ReactNode }) {
  return (
    <div className="empty-state">
      <span className="empty-icon"><FileX2 aria-hidden="true" size={23} /></span>
      <h3>{title}</h3><p>{children}</p>{action}
    </div>
  )
}

export function Loading({ label, rows }: { label: string; rows?: number }) {
  return rows ? (
    <div className="skeleton-list" role="status" aria-label={label}>
      {Array.from({ length: rows }, (_, index) => <div className="skeleton-row" key={index} aria-hidden="true"><span /><span /><span /></div>)}
    </div>
  ) : <div className="loading" role="status"><LoaderCircle aria-hidden="true" size={17} />{label}</div>
}

export function Modal({ title, children, close, busy = false }: { title: string; children: ReactNode; close: () => void; busy?: boolean }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const titleId = useId()
  useEffect(() => {
    const element = dialog.current
    element?.showModal()
    return () => element?.close()
  }, [])

  return (
    <dialog ref={dialog} className="dialog" aria-labelledby={titleId}
      onCancel={(event) => { event.preventDefault(); if (!busy) close() }}
      onClick={(event) => { if (!busy && event.target === event.currentTarget) close() }}>
      <div className="dialog-body">
        <div className="dialog-heading"><h2 id={titleId}>{title}</h2>
          <button className="icon-button" aria-label="Close dialog" onClick={close} disabled={busy}><X size={19} aria-hidden="true" /></button>
        </div>
        {children}
      </div>
    </dialog>
  )
}

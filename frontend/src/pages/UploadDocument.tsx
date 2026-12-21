import { ArrowRight, FileText, Globe2, LoaderCircle, MessageSquareText, UploadCloud, X } from 'lucide-react'
import { useRef, useState, type DragEvent, type FormEvent } from 'react'
import { Link } from 'react-router-dom'
import { documentApi } from '../api/documentApi'
import { ErrorNotice, PageHeading, SuccessNotice } from '../components/common/ui'
import { ContentPreview } from '../components/documents/ContentPreview'
import { useWorkspace } from '../context/workspace'
import type { IngestResult } from '../types/api'
import { chatPath, countChars, formatSize, maxPasteChars, maxUploadMb, nameOf, safeHttpUrl, uploadExtensions, validateFile } from '../utils/documents'

const methods = [
  { id: 'file', label: 'Upload file', icon: UploadCloud },
  { id: 'text', label: 'Paste text', icon: FileText },
  { id: 'url', label: 'Import from URL', icon: Globe2 },
] as const

export function UploadDocument() {
  const { refreshDocuments } = useWorkspace()
  const [method, setMethod] = useState<(typeof methods)[number]['id']>('file')
  const [file, setFile] = useState<File>()
  const [text, setText] = useState('')
  const [url, setUrl] = useState('')
  const [titles, setTitles] = useState({ text: '', url: '' })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<unknown>()
  const [result, setResult] = useState<IngestResult>()
  const [dragging, setDragging] = useState(false)
  const picker = useRef<HTMLInputElement>(null)
  const lock = useRef(false)
  const textLength = countChars(text)

  function chooseFile(candidate: File) {
    const issue = validateFile(candidate)
    setError(issue)
    setFile(issue ? undefined : candidate)
    setResult(undefined)
  }

  function drop(event: DragEvent<HTMLElement>) {
    event.preventDefault()
    setDragging(false)
    if (lock.current) return
    if (event.dataTransfer.files.length > 1) {
      setError('Add one file at a time.')
      return
    }
    const candidate = event.dataTransfer.files[0]
    if (candidate) chooseFile(candidate)
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (lock.current) return
    setError(undefined)
    setResult(undefined)
    let ingest: () => Promise<IngestResult>
    if (method === 'file') {
      if (!file) return setError('Select a file to upload.')
      ingest = () => documentApi.upload(file)
    } else {
      const title = titles[method].trim() || undefined
      if (title && countChars(title) > 255) return setError('Use a title with 255 characters or fewer.')
      if (method === 'text') {
        if (!text.trim()) return setError('Enter or paste the document text.')
        if (textLength > maxPasteChars) return setError(`Use ${maxPasteChars.toLocaleString()} characters or fewer.`)
        ingest = () => documentApi.ingestText({ text, title })
      } else {
        const input = url.trim()
        if (input.length > 2048 || !safeHttpUrl(input)) return setError('Enter a valid public HTTP or HTTPS URL.')
        ingest = () => documentApi.ingestUrl({ url: input, title })
      }
    }

    lock.current = true
    setBusy(true)
    try {
      const data = await ingest()
      setResult(data)
      refreshDocuments()
      if (method === 'file') setFile(undefined)
      if (method === 'text') setText('')
      if (method === 'url') setUrl('')
      if (method !== 'file') setTitles((previous) => ({ ...previous, [method]: '' }))
    } catch (failure) {
      setError(failure)
    } finally {
      lock.current = false
      setBusy(false)
    }
  }

  return (
    <div className="page">
      <PageHeading title="Add document" description="Choose a source to make its contents available for document chat." />
      <div className="card ingest-card">
        <fieldset className="ingest-options" disabled={busy}>
          <legend className="sr-only">Document source</legend>
          {methods.map(({ id, label, icon: Icon }) => <label key={id} className={method === id ? 'selected' : ''}>
            <input className="source-radio" type="radio" name="source" value={id} checked={method === id}
              onChange={() => { setMethod(id); setError(undefined); setResult(undefined) }} />
            <Icon size={18} aria-hidden="true" />{label}
          </label>)}
        </fieldset>
        <form className="ingest-form" onSubmit={submit} noValidate>
          <fieldset className="ingest-fields" disabled={busy}>
            {method === 'file' ? <>
              <input ref={picker} className="sr-only" tabIndex={-1} aria-hidden="true" type="file" accept={uploadExtensions.join(',')}
                onChange={(event) => { const next = event.currentTarget.files?.[0]; if (next) chooseFile(next); event.currentTarget.value = '' }} />
              <div className={`drop-zone ${dragging ? 'drop-active' : ''}`}
                onDragOver={(event) => { event.preventDefault(); if (!busy) setDragging(true) }}
                onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false) }}
                onDrop={drop}>
                <span className="drop-icon"><UploadCloud size={25} aria-hidden="true" /></span>
                <h2>Drag and drop a file here</h2>
                <p>PDF, TXT, PNG, JPEG, or TIFF · Up to {maxUploadMb} MB</p>
                <button type="button" className="button button-secondary" onClick={() => picker.current?.click()}>Browse files</button>
              </div>
              {file && <div className="selected-file"><FileText size={20} aria-hidden="true" /><div className="document-name"><strong>{file.name}</strong><span>{formatSize(file.size)}</span></div>
                <button type="button" className="icon-button" aria-label="Remove selected file" onClick={() => { setFile(undefined); setError(undefined) }}><X size={18} aria-hidden="true" /></button>
              </div>}
            </> : <>
              {method === 'url' && <label className="field">Webpage URL<input name="url" type="url" value={url} placeholder="https://example.org/document" onChange={(event) => setUrl(event.target.value)} aria-describedby="url-help" /><span id="url-help" className="field-note">Enter a publicly accessible HTTP or HTTPS webpage.</span></label>}
              <label className="field">Document title <span className="optional">(optional)</span>
                <input name="title" value={titles[method]} placeholder="Give this document a name" onChange={(event) => setTitles({ ...titles, [method]: event.target.value })} />
              </label>
              {method === 'text' && <label className="field">Document text<textarea name="text" rows={8} value={text} onChange={(event) => setText(event.target.value)} aria-describedby="text-count" />
                <span id="text-count" className={`field-note character-count ${textLength > maxPasteChars ? 'text-danger' : ''}`}>{textLength.toLocaleString()} / {maxPasteChars.toLocaleString()} characters</span>
              </label>}
            </>}
          </fieldset>
          {Boolean(error) && <ErrorNotice error={error} />}
          {busy && <p className="field-note" role="status">{method === 'file' ? 'Uploading and processing your file…' : 'Processing and indexing your document…'}</p>}
          <div className="form-actions"><Link className="text-link" to="/documents">Back to library</Link><button className="button button-primary" disabled={busy}>
            {busy ? <LoaderCircle size={18} className="spin" aria-hidden="true" /> : <ArrowRight size={17} aria-hidden="true" />}
            {busy ? 'Processing…' : method === 'file' ? 'Upload document' : method === 'text' ? 'Add text document' : 'Import webpage'}
          </button></div>
        </form>
      </div>
      {result && <div className="ingest-result">
        <SuccessNotice><strong>{nameOf(result)} was added.</strong><p>{result.num_chunks} indexed {result.num_chunks === 1 ? 'section' : 'sections'}{result.num_pages !== null ? ` · ${result.num_pages} pages` : ''}</p>
          {result.duplicate_of && <p>The backend reused the index for matching content.</p>}
          {Boolean(result.warnings.length) && <ul>{result.warnings.map((warning, index) => <li key={index}>{warning}</li>)}</ul>}
        </SuccessNotice>
        <div className="details-actions">
          <Link className="button button-primary" to={chatPath(result.document_id)}><MessageSquareText size={17} aria-hidden="true" />Open chat</Link>
          <Link className="button button-secondary" to={`/documents/${encodeURIComponent(result.document_id)}`}>View document</Link>
        </div>
        {result.source_type === 'text' && (
          <ContentPreview
            key={result.document_id}
            documentId={result.document_id}
            openLabel="Preview Content"
            closeLabel="Hide Preview"
          />
        )}
      </div>}
    </div>
  )
}

import { ArrowUp, FilePlus2, MessageSquareText, PanelRightOpen, Plus, Scale } from 'lucide-react'
import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { documentApi } from '../api/documentApi'
import { ChatAnswer } from '../components/chat/ChatAnswer'
import { SourcePanel } from '../components/chat/SourcePanel'
import { EmptyState, ErrorNotice, Loading, PageHeading } from '../components/common/ui'
import { useWorkspace } from '../context/workspace'
import { useConversations } from '../hooks/useConversations'
import { useResource } from '../hooks/useResource'
import type { DocumentMetadata } from '../types/api'
import { countChars, maxQuestionChars, nameOf } from '../utils/documents'

export function ChatPage() {
  const [params, setParams] = useSearchParams()
  const id = params.get('document') || ''
  const { revision, refreshDocuments } = useWorkspace()
  const library = useResource(documentApi.all, revision)
  const loadDocument = useCallback((signal: AbortSignal) => documentApi.get(id, signal), [id])
  const selected = useResource(loadDocument, revision, Boolean(id))
  const conversation = useConversations(selected.data?.status === 'ready' ? id : undefined)
  const available = (library.data ?? []).filter((document) => document.status === 'ready')
  const needsSelectedOption = id && !available.some((document) => document.document_id === id)

  return (
    <div className="page chat-page">
      <PageHeading title="Document chat" description="Ask questions about a selected document and review the supporting sources." />
      <div className="card chat-toolbar">
        <label className="document-selector">
          <span>Document</span>
          <select value={id} onChange={(event) => setParams(event.target.value ? { document: event.target.value } : {})}
            disabled={library.loading && !id}>
            <option value="">{library.loading ? 'Loading documents…' : 'Select a document'}</option>
            {needsSelectedOption && <option value={id}>{selected.data ? nameOf(selected.data) : selected.loading ? 'Loading selected document…' : 'Selected document unavailable'}</option>}
            {available.map((document) => <option key={document.document_id} value={document.document_id}>{nameOf(document)}</option>)}
          </select>
        </label>
        <button className="button button-secondary" onClick={conversation.startNew}
          disabled={!selected.data || selected.data.status !== 'ready' || Boolean(conversation.thread.pending) || conversation.restoring}>
          <Plus size={18} aria-hidden="true" />New conversation
        </button>
      </div>
      {Boolean(library.error) && <ErrorNotice error={library.error} retry={refreshDocuments} />}
      {Boolean(selected.error) && <ErrorNotice error={selected.error} retry={refreshDocuments} />}
      {selected.loading && <div className="card"><Loading label="Loading selected document" rows={2} /></div>}
      {selected.data && selected.data.status !== 'ready' && <ErrorNotice error="This document is currently unavailable for chat. Select another ready document or refresh." retry={refreshDocuments} />}
      {selected.data?.status === 'ready' && <ChatThread key={id} document={selected.data} conversation={conversation} />}
      {!id && !library.loading && !library.error && <section className="card">
        {available.length ? <EmptyState title="Select a document to start">Choose a ready document from the menu above.</EmptyState>
          : <EmptyState title="No documents are ready for chat" action={<Link className="button button-primary" to="/upload"><FilePlus2 size={18} aria-hidden="true" />Add document</Link>}>Add a document or check its processing status in the library.</EmptyState>}
      </section>}
      <p className="legal-disclaimer"><Scale size={16} aria-hidden="true" />AI-generated legal document explanations are informational and are not a substitute for professional legal advice.</p>
    </div>
  )
}

function ChatThread({ document, conversation }: { document: DocumentMetadata; conversation: ReturnType<typeof useConversations> }) {
  const { thread, restoring, retryHistory, send } = conversation
  const [draft, setDraft] = useState('')
  const [panelOpen, setPanelOpen] = useState(true)
  const [selection, setSelection] = useState<{ messageId: string; index?: number }>()
  const transcript = useRef<HTMLDivElement>(null)
  const sourcesButton = useRef<HTMLButtonElement>(null)
  const restorePanelFocus = useRef(false)
  const answers = thread.messages.filter((message) => message.role === 'assistant')
  const chosenAnswer = selection && answers.find((message) => message.id === selection.messageId)
  const activeAnswer = chosenAnswer ?? answers.at(-1)
  const activeSelection = chosenAnswer ? selection : undefined
  const questionLength = countChars(draft.trim())
  const disabled = restoring || Boolean(thread.pending || thread.historyError)

  useEffect(() => {
    if (transcript.current) transcript.current.scrollTop = transcript.current.scrollHeight
  }, [thread.messages, thread.pending, thread.failure, restoring])

  useEffect(() => {
    if (!panelOpen && restorePanelFocus.current) {
      sourcesButton.current?.focus()
      restorePanelFocus.current = false
    }
  }, [panelOpen])

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (disabled || questionLength < 1 || questionLength > maxQuestionChars) return
    setDraft('')
    setSelection(undefined)
    void send(draft.trim())
  }

  return (
    <div className={`chat-grid ${panelOpen ? '' : 'panel-closed'}`}>
      <section className="card chat-card" aria-labelledby="chat-thread-heading">
        <header className="chat-heading"><span className="section-icon"><MessageSquareText size={19} aria-hidden="true" /></span>
          <h2 id="chat-thread-heading">{nameOf(document)}</h2>
          {!panelOpen && <button ref={sourcesButton} className="icon-button" aria-label="Show sources panel" title="Show sources panel" onClick={() => setPanelOpen(true)}><PanelRightOpen size={19} aria-hidden="true" /></button>}
        </header>
        <div ref={transcript} className="chat-transcript" role="log" aria-label="Conversation" aria-busy={restoring} tabIndex={0}>
          {restoring && <Loading label="Restoring conversation…" />}
          {Boolean(thread.historyError) && <ErrorNotice error={thread.historyError} retry={retryHistory} />}
          {thread.notice && <p className="field-note" role="status">{thread.notice}</p>}
          {!disabled && !thread.messages.length && !thread.failure && <div className="chat-empty">
            <span className="empty-icon"><MessageSquareText size={23} aria-hidden="true" /></span>
            <h3>Ask about this document</h3><p>Ask for a summary, a specific clause, or an explanation of a term.</p>
          </div>}
          {thread.messages.map((message) => message.role === 'user'
            ? <p className="user-message" aria-label="Your question" key={message.id}>{message.question}</p>
            : <ChatAnswer key={message.id} answer={message.answer} showSources={(index) => {
              setSelection({ messageId: message.id, index }); setPanelOpen(true)
            }} />)}
          {(thread.pending || thread.failure) && <p className="user-message" aria-label="Your question">{thread.pending || thread.failure?.question}</p>}
          {thread.pending && <Loading label="Gathering evidence and generating an answer…" />}
          {thread.failure && <ErrorNotice error={thread.failure.error} retry={() => { if (thread.failure) void send(thread.failure.question) }} />}
        </div>
        <form className="composer" onSubmit={submit}>
          <div className="composer-box">
            <textarea rows={2} aria-label="Question" placeholder="Ask a question about this document…" value={draft}
              disabled={disabled} onChange={(event) => setDraft(event.target.value)} aria-describedby="question-count"
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault()
                  event.currentTarget.form?.requestSubmit()
                }
              }} />
            <button className="button button-primary send-button" aria-label="Send question" title="Send question"
              disabled={disabled || questionLength < 1 || questionLength > maxQuestionChars}><ArrowUp size={20} aria-hidden="true" /></button>
          </div>
          <div className="composer-meta"><span>Shift + Enter for a new line</span><span id="question-count" className={questionLength > maxQuestionChars ? 'text-danger' : undefined}>{questionLength} / {maxQuestionChars}</span></div>
        </form>
      </section>
      {panelOpen && <SourcePanel document={document} citations={activeAnswer?.answer.citations ?? []} selection={activeSelection}
        close={() => { setPanelOpen(false); restorePanelFocus.current = true }} />}
    </div>
  )
}

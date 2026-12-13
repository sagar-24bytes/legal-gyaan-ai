import { Check, Copy, Quote, Scale } from 'lucide-react'
import { useState } from 'react'
import ReactMarkdown from 'react-markdown'
import type { AnswerResponse } from '../../types/api'

const statuses: Partial<Record<AnswerResponse['status'], string>> = {
  partially_answered: 'Partial answer',
  abstained: 'Insufficient evidence',
  needs_clarification: 'Clarification needed',
}

export function ChatAnswer({ answer, showSources }: { answer: AnswerResponse; showSources: (index?: number) => void }) {
  const [copyStatus, setCopyStatus] = useState<'idle' | 'copied' | 'failed'>('idle')
  const citations = answer.citations ?? []

  async function copy() {
    try {
      await navigator.clipboard.writeText(answer.answer)
      setCopyStatus('copied')
    } catch { setCopyStatus('failed') }
  }

  return (
    <article className="assistant-message" aria-label="Legal Gyaan AI answer">
      <div className="message-avatar"><Scale size={17} aria-hidden="true" /></div>
      <div className="answer-content">
        <header><strong>Legal Gyaan AI</strong>{statuses[answer.status] && <span className="answer-status">{statuses[answer.status]}</span>}</header>
        <div className="markdown"><ReactMarkdown skipHtml disallowedElements={['img']}>{answer.answer}</ReactMarkdown></div>
        {Boolean(answer.warnings?.length) && <details className="answer-notes"><summary>Answer notes</summary><ul>{answer.warnings?.map((warning, index) => <li key={index}>{warning}</li>)}</ul></details>}
        <div className="answer-actions">
          <button className="button button-small button-secondary" onClick={copy}>
            {copyStatus === 'copied' ? <Check size={15} aria-hidden="true" /> : <Copy size={15} aria-hidden="true" />}
            {copyStatus === 'copied' ? 'Copied' : 'Copy answer'}
          </button>
          {citations.length > 0 && <button className="button button-small button-secondary source-toggle" onClick={() => showSources()}>
            <Quote size={15} aria-hidden="true" />{citations.length} {citations.length === 1 ? 'source' : 'sources'}
          </button>}
          {citations.map((citation, index) => <button key={index} className="citation-index" aria-label={`Open citation ${index + 1}${citation.page != null ? `, page ${citation.page}` : ''}`}
            title={citation.page != null ? `Page ${citation.page}` : citation.source_name} onClick={() => showSources(index)}>{index + 1}</button>)}
        </div>
        {copyStatus === 'failed' && <p className="field-note text-danger" role="alert">Could not copy the answer. You can select and copy the text.</p>}
      </div>
    </article>
  )
}

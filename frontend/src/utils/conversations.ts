import type { AnswerResponse, ConversationHistory } from '../types/api'

export type ChatMessage =
  | { id: string; role: 'user'; question: string }
  | { id: string; role: 'assistant'; answer: AnswerResponse }

const keyFor = (documentId: string) => `legal-gyaan:conversation:${documentId}`

export function readConversation(documentId: string) {
  try { return window.sessionStorage.getItem(keyFor(documentId)) || null }
  catch { return null }
}

export function rememberConversation(documentId: string, conversationId: string) {
  try { window.sessionStorage.setItem(keyFor(documentId), conversationId) }
  catch { /* The conversation can still continue in memory. */ }
}

export function forgetConversation(documentId: string) {
  try { window.sessionStorage.removeItem(keyFor(documentId)) }
  catch { /* Storage can be unavailable. */ }
}

const answerStatuses = new Set(['answered', 'partially_answered', 'abstained', 'needs_clarification'])

export function messagesFromHistory(history: ConversationHistory): ChatMessage[] {
  return history.messages.flatMap<ChatMessage>(({ message_id: id, role, content }) => {
    if (role === 'user' && typeof content.question === 'string') return [{ id, role, question: content.question }]
    if (role === 'assistant' && typeof content.answer === 'string' && answerStatuses.has(String(content.status))) {
      return [{ id, role, answer: content as unknown as AnswerResponse }]
    }
    return []
  })
}

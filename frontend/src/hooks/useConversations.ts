import { useEffect, useRef, useState } from 'react'
import { ApiError } from '../api/apiClient'
import { chatApi } from '../api/chatApi'
import { forgetConversation, messagesFromHistory, readConversation, rememberConversation, type ChatMessage } from '../utils/conversations'

interface Thread {
  conversationId: string | null
  messages: ChatMessage[]
  pending?: string
  failure?: { question: string; error: unknown }
  historyError?: unknown
  notice?: string
}

const emptyThread: Thread = { conversationId: null, messages: [] }

export function useConversations(documentId: string | undefined) {
  const [threads, setThreads] = useState<Record<string, Thread>>({})
  const activeRequests = useRef(new Set<string>())
  const existing = documentId ? threads[documentId] : undefined
  const savedId = documentId && !existing ? readConversation(documentId) : null
  const restoring = Boolean(savedId)
  const thread = existing ?? emptyThread

  useEffect(() => {
    if (!documentId || !savedId) return
    const controller = new AbortController()
    const restore = async () => {
      try {
        const history = await chatApi.history(savedId, controller.signal)
        if (history.document_id !== documentId || history.conversation_id !== savedId) {
          throw new ApiError('The saved conversation could not be restored for this document.', 404)
        }
        if (!controller.signal.aborted) {
          setThreads((previous) => ({ ...previous, [documentId]: { conversationId: savedId, messages: messagesFromHistory(history) } }))
        }
      } catch (error) {
        if (controller.signal.aborted) return
        let restored: Thread = { ...emptyThread, conversationId: savedId, historyError: error }
        if (error instanceof ApiError && (error.status === 404 || error.status === 410)) {
          forgetConversation(documentId)
          restored = { ...emptyThread, notice: 'The saved conversation is unavailable. You can start a new one here.' }
        }
        setThreads((previous) => ({ ...previous, [documentId]: restored }))
      }
    }
    void restore()
    return () => controller.abort()
  }, [documentId, savedId])

  function retryHistory() {
    if (!documentId) return
    setThreads((previous) => {
      const updated = { ...previous }
      delete updated[documentId]
      return updated
    })
  }

  function startNew() {
    if (!documentId || activeRequests.current.has(documentId)) return
    forgetConversation(documentId)
    setThreads((previous) => ({ ...previous, [documentId]: emptyThread }))
  }

  async function send(question: string) {
    if (!documentId || restoring || thread.historyError || activeRequests.current.has(documentId)) return
    activeRequests.current.add(documentId)
    setThreads((previous) => ({ ...previous, [documentId]: { ...thread, pending: question, failure: undefined, notice: undefined } }))
    try {
      const result = await chatApi.ask({ document_id: documentId, conversation_id: thread.conversationId, question })
      if (result.document_id !== documentId || !result.conversation_id ||
        (thread.conversationId && result.conversation_id !== thread.conversationId)) {
        throw new ApiError('The reply could not be matched to this conversation. Please try again.', 200)
      }
      rememberConversation(documentId, result.conversation_id)
      const id = `${result.conversation_id}-${thread.messages.length}`
      setThreads((previous) => ({
        ...previous,
        [documentId]: {
          conversationId: result.conversation_id,
          messages: [
            ...thread.messages,
            { id: `${id}-user`, role: 'user', question },
            { id: `${id}-assistant`, role: 'assistant', answer: result.response },
          ],
        },
      }))
    } catch (error) {
      setThreads((previous) => ({ ...previous, [documentId]: { ...thread, notice: undefined, failure: { question, error } } }))
    } finally {
      activeRequests.current.delete(documentId)
    }
  }

  return { thread, restoring, send, startNew, retryHistory }
}

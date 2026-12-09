import { act, renderHook, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { chatApi } from '../src/api/chatApi'
import { useConversations } from '../src/hooks/useConversations'
import type { ChatResponse } from '../src/types/api'
import { readConversation, rememberConversation } from '../src/utils/conversations'
import { answer, conversationId, documentId, otherConversationId, otherId } from './fixtures'

it('keeps in-flight replies and follow-ups associated with their original document', async () => {
  let finish!: (result: ChatResponse) => void
  const waiting = new Promise<ChatResponse>((resolve) => { finish = resolve })
  const ask = vi.spyOn(chatApi, 'ask')
    .mockReturnValueOnce(waiting)
    .mockResolvedValueOnce({ document_id: otherId, conversation_id: otherConversationId, response: answer })
    .mockResolvedValueOnce({ document_id: documentId, conversation_id: conversationId, response: answer })
  const { result, rerender } = renderHook(({ id }) => useConversations(id), { initialProps: { id: documentId } })
  act(() => { void result.current.send('First document') })
  rerender({ id: otherId })
  await act(() => result.current.send('Second document'))
  await act(async () => { finish({ document_id: documentId, conversation_id: conversationId, response: answer }) })
  expect(result.current.thread.conversationId).toBe(otherConversationId)
  rerender({ id: documentId })
  expect(result.current.thread.messages[0]).toMatchObject({ question: 'First document' })
  await act(() => result.current.send('Follow-up'))
  expect(ask.mock.calls.map(([input]) => [input.document_id, input.conversation_id])).toEqual([
    [documentId, null], [otherId, null], [documentId, conversationId],
  ])
  act(() => result.current.startNew())
  expect(readConversation(documentId)).toBeNull()
  expect(readConversation(otherId)).toBe(otherConversationId)
})

it('restores chronological questions and nested answers from the conversation API', async () => {
  rememberConversation(documentId, conversationId)
  const history = vi.spyOn(chatApi, 'history').mockResolvedValue({
    conversation_id: conversationId, document_id: documentId, document_source_name: 'agreement.pdf',
    document_title: null, created_at: '2025-01-04',
    messages: [
      { message_id: '1', role: 'user', content: { question: 'When?' }, created_at: '2025-01-04' },
      { message_id: '2', role: 'assistant', content: { ...answer }, created_at: '2025-01-04' },
    ],
  })
  const { result } = renderHook(() => useConversations(documentId))
  await waitFor(() => expect(result.current.restoring).toBe(false))
  expect(history).toHaveBeenCalledWith(conversationId, expect.any(AbortSignal))
  expect(result.current.thread.messages).toEqual([
    { id: '1', role: 'user', question: 'When?' }, { id: '2', role: 'assistant', answer },
  ])
})

it('shows a retryable failure and suppresses duplicate sends while pending', async () => {
  const ask = vi.spyOn(chatApi, 'ask')
    .mockRejectedValueOnce(new Error('model offline'))
    .mockResolvedValueOnce({ document_id: documentId, conversation_id: conversationId, response: answer })
  const { result } = renderHook(() => useConversations(documentId))
  await act(async () => {
    await Promise.all([result.current.send('When?'), result.current.send('When?')])
  })
  expect(ask).toHaveBeenCalledTimes(1)
  expect(result.current.thread.failure?.question).toBe('When?')
  await act(() => result.current.send('When?'))
  expect(result.current.thread.failure).toBeUndefined()
  expect(result.current.thread.messages).toHaveLength(2)
})

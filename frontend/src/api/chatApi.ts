import type { ChatRequest, ChatResponse, ConversationHistory } from '../types/api'
import { apiJson, postJson } from './apiClient'

export const chatApi = {
  ask(request: ChatRequest) {
    return apiJson<ChatResponse>('/chat', postJson(request))
  },
  history(id: string, signal?: AbortSignal) {
    return apiJson<ConversationHistory>(`/conversations/${encodeURIComponent(id)}`, { signal })
  },
}

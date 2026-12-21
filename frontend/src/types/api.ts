export type SourceType = 'pdf' | 'txt' | 'text' | 'image' | 'url'

export interface DocumentMetadata {
  document_id: string
  source_type: string
  source_name: string
  title: string | null
  url: string | null
  num_pages: number | null
  num_chunks: number
  status: string
  warnings: string[]
  content_hash: string | null
  created_at: string
}

export interface DocumentContentResponse {
  document_id: string
  source_type: string
  source_name: string
  title: string | null
  content: string
  num_chunks: number
}

export interface DocumentList {
  items: DocumentMetadata[]
  total: number
}

export interface IngestResult {
  document_id: string
  source_type: SourceType
  source_name: string
  title: string | null
  url: string | null
  num_pages: number | null
  num_chunks: number
  content_hash: string
  duplicate_of: string | null
  warnings: string[]
}

export interface DeleteResult {
  document_id: string
  deleted: boolean
  canonical_index_deleted: boolean
}

export interface HealthResponse {
  status: string
  ollama: boolean
  chroma: boolean
  tesseract: boolean
  version: string
}

export interface ReadinessResponse extends HealthResponse {
  database: boolean
}

export interface Citation {
  chunk_id: string
  quote: string
  source_type: SourceType
  source_name: string
  page?: number | null
  url?: string | null
  title?: string | null
}

export interface AnswerResponse {
  status: 'answered' | 'partially_answered' | 'abstained' | 'needs_clarification'
  answer: string
  claims?: { text: string; citation_indices: number[] }[]
  citations?: Citation[]
  warnings?: string[]
  retry_count?: number
  latency_ms?: number | null
}

export interface ChatRequest {
  document_id: string
  question: string
  conversation_id: string | null
}

export interface ChatResponse {
  conversation_id: string
  document_id: string
  response: AnswerResponse
}

export interface ConversationHistory {
  conversation_id: string
  document_id: string
  document_source_name: string | null
  document_title: string | null
  created_at: string
  messages: {
    message_id: string
    role: string
    content: Record<string, unknown>
    created_at: string
  }[]
}

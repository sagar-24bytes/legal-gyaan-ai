import type { AnswerResponse, DocumentMetadata, IngestResult } from '../src/types/api'

export const documentId = 'doc_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
export const otherId = 'doc_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'
export const conversationId = 'conv_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
export const otherConversationId = 'conv_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'

export const pdf: DocumentMetadata = {
  document_id: documentId, source_type: 'pdf', title: 'Service Agreement', source_name: 'agreement.pdf',
  url: null, num_pages: 3, num_chunks: 7, status: 'ready', warnings: [], content_hash: 'hash-test',
  created_at: '2025-01-15T12:00:00',
}

export const result: IngestResult = {
  document_id: documentId, source_type: 'pdf', title: pdf.title, source_name: pdf.source_name,
  url: null, num_pages: 3, num_chunks: 7, content_hash: 'hash-test',
  duplicate_of: null, warnings: [],
}

export const answer: AnswerResponse = {
  status: 'answered', answer: 'Payment is due within **30 days**. [1]',
  citations: [{ chunk_id: 'quote', quote: 'Payment shall be made within 30 days.', source_type: 'pdf', source_name: pdf.source_name, page: 2 }],
  claims: [{ text: 'Payment is due within 30 days.', citation_indices: [0] }], warnings: [],
}

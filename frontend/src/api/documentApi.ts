import type { DeleteResult, DocumentContentResponse, DocumentList, DocumentMetadata, IngestResult } from '../types/api'
import { ApiError, apiJson, apiRequest, postJson } from './apiClient'

const documentPath = (id: string) => `/documents/${encodeURIComponent(id)}`

export const documentApi = {
  list(limit: number, offset: number, signal?: AbortSignal) {
    return apiJson<DocumentList>(`/documents?limit=${limit}&offset=${offset}`, { signal })
  },
  async all(signal: AbortSignal) {
    const items = new Map<string, DocumentMetadata>()
    const limit = 100
    for (let offset = 0; ; offset += limit) {
      const page = await documentApi.list(limit, offset, signal)
      page.items.forEach((document) => items.set(document.document_id, document))
      if (page.items.length < limit || offset + limit >= page.total) return [...items.values()]
    }
  },
  get(id: string, signal?: AbortSignal) {
    return apiJson<DocumentMetadata>(documentPath(id), { signal })
  },
  getContent(id: string, signal?: AbortSignal) {
    return apiJson<DocumentContentResponse>(`${documentPath(id)}/content`, { signal })
  },
  upload(file: File) {
    const body = new FormData()
    body.set('file', file)
    return apiJson<IngestResult>('/documents/upload', { method: 'POST', body })
  },
  ingestText(payload: { text: string; title?: string }) {
    return apiJson<IngestResult>('/documents/text', postJson(payload))
  },
  ingestUrl(payload: { url: string; title?: string }) {
    return apiJson<IngestResult>('/documents/url', postJson(payload))
  },
  async remove(id: string) {
    const result = await apiJson<DeleteResult>(documentPath(id), { method: 'DELETE' })
    if (!result.deleted || result.document_id !== id) {
      throw new ApiError('The backend did not confirm the deletion. Refresh the library and try again.', 200)
    }
    return result
  },
  async download(id: string, fallbackName: string) {
    const response = await apiRequest(`${documentPath(id)}/file`)
    const disposition = response.headers.get('Content-Disposition') || ''
    const encoded = /filename\*=utf-8''([^;]+)/i.exec(disposition)?.[1]
    const plain = /filename="([^"]+)"|filename=([^;]+)/i.exec(disposition)
    let filename = plain?.[1] || plain?.[2] || fallbackName
    if (encoded) {
      try { filename = decodeURIComponent(encoded) } catch { /* Use the plain filename. */ }
    }
    const blob = await response.blob()
    const url = URL.createObjectURL(blob)
    const link = window.document.createElement('a')
    link.href = url
    // eslint-disable-next-line no-control-regex -- Attachment names can contain encoded control characters.
    link.download = filename.replace(/[\\/\u0000-\u001f]/g, '_')
    window.document.body.append(link)
    try { link.click() } finally {
      link.remove()
      window.setTimeout(() => URL.revokeObjectURL(url), 30_000)
    }
  },
}

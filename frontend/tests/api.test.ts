import { describe, expect, it, vi } from 'vitest'
import { apiJson } from '../src/api/apiClient'
import { documentApi } from '../src/api/documentApi'
import { chatApi } from '../src/api/chatApi'
import { documentId, conversationId, pdf } from './fixtures'

describe('API contracts', () => {
  it('lets the browser encode the multipart file field', async () => {
    const fetch = vi.fn().mockResolvedValue(Response.json({ document_id: documentId }))
    vi.stubGlobal('fetch', fetch)
    const file = new File(['test file'], 'agreement.txt')
    await documentApi.upload(file)
    const [path, options] = fetch.mock.calls[0]
    expect(path).toBe('/api/documents/upload')
    expect(options.method).toBe('POST')
    expect(options.headers).toBeUndefined()
    expect(options.body.get('file')).toBe(file)
  })

  it('sends the selected document and the conversation ID as JSON', async () => {
    const fetch = vi.fn().mockResolvedValue(Response.json({ conversation_id: conversationId }))
    vi.stubGlobal('fetch', fetch)
    const request = { question: 'What is the term?', document_id: documentId, conversation_id: null }
    await chatApi.ask(request)
    expect(fetch).toHaveBeenCalledWith('/api/chat', expect.objectContaining({
      method: 'POST', body: JSON.stringify(request), credentials: 'same-origin',
    }))
  })

  it('requests each required page and deduplicates overlapping IDs', async () => {
    const firstPage = Array.from({ length: 100 }, (_, index) => ({ ...pdf, document_id: `doc_${index}` }))
    const fetch = vi.fn()
      .mockResolvedValueOnce(Response.json({ items: firstPage, total: 101 }))
      .mockResolvedValueOnce(Response.json({ items: [firstPage[99], pdf], total: 101 }))
    vi.stubGlobal('fetch', fetch)
    await expect(documentApi.all(new AbortController().signal)).resolves.toHaveLength(101)
    expect(fetch.mock.calls.map(([url]) => url)).toEqual([
      '/api/documents?limit=100&offset=0', '/api/documents?limit=100&offset=100',
    ])
  })

  it('maps authentication errors and refuses unconfirmed deletions', async () => {
    const fetch = vi.fn()
      .mockResolvedValueOnce(Response.json({ error: { code: 'UNAUTHORIZED', message: 'Unauthorized' } }, { status: 401 }))
      .mockResolvedValueOnce(Response.json({ document_id: documentId, deleted: false, canonical_index_deleted: false }))
    vi.stubGlobal('fetch', fetch)
    await expect(apiJson('/documents')).rejects.toMatchObject({ status: 401, message: expect.stringContaining('server-side proxy') })
    await expect(documentApi.remove(documentId)).rejects.toThrow('did not confirm')
  })

  it('maps transport errors and preserves caller cancellation', async () => {
    const error = new DOMException('Aborted', 'AbortError')
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(error))
    await expect(apiJson('/health')).rejects.toMatchObject({ code: 'BACKEND_UNREACHABLE' })
    await expect(apiJson('/health', { signal: AbortSignal.abort() })).rejects.toBe(error)
  })
})

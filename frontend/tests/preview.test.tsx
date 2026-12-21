import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'
import { ContentPreview } from '../src/components/documents/ContentPreview'
import { WorkspaceContext } from '../src/context/workspace'
import { DocumentDetails } from '../src/pages/DocumentDetails'
import { UploadDocument } from '../src/pages/UploadDocument'
import { pdf } from './fixtures'

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

const workspaceValue = {
  revision: 0,
  refreshDocuments: vi.fn(),
  connection: { data: undefined, loading: false, error: undefined },
  readiness: { data: undefined, loading: false, error: undefined },
  refreshHealth: vi.fn(),
}

describe('Pasted-text ContentPreview', () => {
  it('loads and displays preserved paragraphs on toggle and supports retry on error', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(jsonResponse({ error: { code: 'INTERNAL_ERROR', message: 'Preview unavailable.' } }, 500))
      .mockResolvedValueOnce(jsonResponse({
        document_id: 'doc_1',
        source_type: 'text',
        source_name: 'SLA Notes',
        title: 'SLA Notes',
        content: 'Heading One\n\nParagraph with 99.5% uptime.',
        num_chunks: 2,
      }))

    const user = userEvent.setup()
    render(<ContentPreview documentId="doc_1" />)

    await user.click(screen.getByRole('button', { name: 'View Text' }))
    expect(await screen.findByText(/could not complete this request/i)).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /retry|try again/i }))
    expect(await screen.findByText(/Paragraph with 99\.5% uptime\./)).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledTimes(2)
    expect(fetchMock.mock.calls[0][0]).toContain('/documents/doc_1/content')
  })

  it('shows Preview Content button after pasted-text upload', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input)
      if (url.endsWith('/documents/text')) {
        return jsonResponse({
          document_id: 'doc_text_42',
          source_type: 'text',
          source_name: 'Notes',
          title: 'Notes',
          url: null,
          num_pages: 1,
          num_chunks: 1,
          content_hash: 'hash_42',
          duplicate_of: null,
          warnings: [],
        })
      }
      if (url.endsWith('/documents/doc_text_42/content')) {
        return jsonResponse({
          document_id: 'doc_text_42',
          source_type: 'text',
          source_name: 'Notes',
          title: 'Notes',
          content: 'Acme SLA uptime is 99.5%.',
          num_chunks: 1,
        })
      }
      return jsonResponse({ items: [], total: 0 })
    })

    const user = userEvent.setup()
    render(
      <WorkspaceContext.Provider value={workspaceValue}>
        <MemoryRouter initialEntries={['/upload']}>
          <UploadDocument />
        </MemoryRouter>
      </WorkspaceContext.Provider>,
    )

    await user.click(screen.getByLabelText('Paste text'))
    await user.type(screen.getByLabelText(/document title/i), 'Notes')
    await user.type(screen.getByLabelText(/document text/i), 'Acme SLA uptime is 99.5%.')
    await user.click(screen.getByRole('button', { name: 'Add text document' }))

    const previewBtn = await screen.findByRole('button', { name: 'Preview Content' })
    await user.click(previewBtn)
    expect(await screen.findByText('Acme SLA uptime is 99.5%.')).toBeInTheDocument()
  })

  it('shows View Text on DocumentDetails for pasted text only', async () => {
    const pastedDoc = {
      ...pdf,
      document_id: 'doc_text_99',
      source_type: 'text',
      source_name: 'Pasted Contract',
      title: 'Pasted Contract',
      status: 'ready',
    }
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input)
      if (url.endsWith('/documents/doc_text_99')) return jsonResponse(pastedDoc)
      if (url.endsWith('/documents/doc_text_99/content')) {
        return jsonResponse({
          document_id: 'doc_text_99',
          source_type: 'text',
          source_name: 'Pasted Contract',
          title: 'Pasted Contract',
          content: 'Notice period is 30 days.',
          num_chunks: 1,
        })
      }
      return jsonResponse(pdf)
    })

    const user = userEvent.setup()
    const { unmount } = render(
      <WorkspaceContext.Provider value={workspaceValue}>
        <MemoryRouter initialEntries={['/documents/doc_text_99']}>
          <Routes>
            <Route path="/documents/:id" element={<DocumentDetails />} />
          </Routes>
        </MemoryRouter>
      </WorkspaceContext.Provider>,
    )

    const viewBtn = await screen.findByRole('button', { name: 'View Text' })
    await user.click(viewBtn)
    expect(await screen.findByText('Notice period is 30 days.')).toBeInTheDocument()
    unmount()

    render(
      <WorkspaceContext.Provider value={workspaceValue}>
        <MemoryRouter initialEntries={[`/documents/${pdf.document_id}`]}>
          <Routes>
            <Route path="/documents/:id" element={<DocumentDetails />} />
          </Routes>
        </MemoryRouter>
      </WorkspaceContext.Provider>,
    )

    await waitFor(() => expect(screen.getByText('Service Agreement')).toBeInTheDocument())
    expect(screen.queryByRole('button', { name: 'View Text' })).not.toBeInTheDocument()
  })
})

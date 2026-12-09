import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { expect, it, vi } from 'vitest'
import { documentApi } from '../src/api/documentApi'
import { ChatAnswer } from '../src/components/chat/ChatAnswer'
import { SourcePanel } from '../src/components/chat/SourcePanel'
import { WorkspaceProvider } from '../src/context/WorkspaceProvider'
import { DocumentLibrary } from '../src/pages/DocumentLibrary'
import { UploadDocument } from '../src/pages/UploadDocument'
import { answer, documentId, pdf, result } from './fixtures'

function renderPage(page: React.ReactNode) {
  vi.stubGlobal('fetch', vi.fn().mockImplementation(() => Promise.resolve(Response.json({ status: 'ok' }))))
  return render(<MemoryRouter><WorkspaceProvider>{page}</WorkspaceProvider></MemoryRouter>)
}

it('validates pasted text and displays the backend document ID in resulting links', async () => {
  const user = userEvent.setup()
  const ingest = vi.spyOn(documentApi, 'ingestText').mockResolvedValue({ ...result, title: 'Example policy' })
  renderPage(<UploadDocument />)

  await user.click(screen.getByRole('radio', { name: 'Paste text' }))
  await user.click(screen.getByRole('button', { name: 'Add text document' }))
  expect(screen.getByRole('alert')).toHaveTextContent('Enter or paste')
  expect(ingest).not.toHaveBeenCalled()

  await user.type(screen.getByRole('textbox', { name: /document title/i }), 'Example policy')
  await user.type(screen.getByRole('textbox', { name: /document text/i }), 'Payment within 30 days.')
  await user.click(screen.getByRole('button', { name: 'Add text document' }))
  expect(await screen.findByText('Example policy was added.')).toBeVisible()
  expect(screen.getByRole('link', { name: 'Open chat' })).toHaveAttribute('href', `/chat?document=${documentId}`)
  expect(ingest).toHaveBeenCalledWith({ title: 'Example policy', text: 'Payment within 30 days.' })
})

it('lists actual names and searches across backend result pages', async () => {
  const user = userEvent.setup()
  vi.spyOn(documentApi, 'list').mockResolvedValue({ items: [pdf], total: 11 })
  vi.spyOn(documentApi, 'all').mockResolvedValue([pdf, { ...pdf, document_id: 'doc_other', title: 'Privacy Policy' }])
  renderPage(<DocumentLibrary />)
  expect(await screen.findByRole('link', { name: /^service agreement/i })).toBeVisible()
  expect(screen.getByRole('button', { name: /next/i })).toBeEnabled()
  await user.type(screen.getByRole('searchbox'), 'privacy')
  expect(await screen.findByRole('link', { name: /^privacy policy/i })).toBeVisible()
  expect(screen.queryByRole('link', { name: /^service agreement/i })).toBeNull()
})

it('renders Markdown, opens a citation and copies the backend answer', async () => {
  const user = userEvent.setup()
  const open = vi.fn()
  render(<ChatAnswer answer={answer} showSources={open} />)
  expect(screen.getByText('30 days').tagName).toBe('STRONG')
  await user.click(screen.getByRole('button', { name: 'Open citation 1, page 2' }))
  expect(open).toHaveBeenCalledWith(0)
  await user.click(screen.getByRole('button', { name: 'Copy answer' }))
  expect(await screen.findByRole('button', { name: 'Copied' })).toBeVisible()
  expect(await navigator.clipboard.readText()).toBe(answer.answer)
})

it('shows the actual citation quote and page, and handles missing citations', () => {
  const panel = (withCitations: boolean) => <MemoryRouter><SourcePanel document={pdf}
    citations={withCitations ? answer.citations ?? [] : []} close={() => undefined} /></MemoryRouter>
  const { rerender } = render(panel(true))
  const citations = within(screen.getByRole('list', { name: 'Citations for selected answer' }))
  expect(citations.getByText('PDF · Page 2')).toBeVisible()
  expect(citations.getByText(answer.citations![0].quote)).toBeVisible()
  rerender(panel(false))
  expect(screen.getByText(/Supporting quotes appear here/)).toBeVisible()
})

import { expect, test, type Page } from '@playwright/test'
import type { ChatResponse, IngestResult } from '../src/types/api'

const importUrl = process.env.E2E_IMPORT_URL?.trim()
const policy = 'The payment deadline is 37 calendar days after receipt of the invoice.'

function policyPdf(run: string) {
  const stream = `BT /F1 11 Tf 40 750 Td (Disposable Legal Gyaan AI test ${run}.) Tj 0 -18 Td (${policy}) Tj ET`
  const objects = [
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Count 1 /Kids [3 0 R] >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
    `<< /Length ${Buffer.byteLength(stream)} >>\nstream\n${stream}\nendstream`,
  ]
  let file = '%PDF-1.4\n'
  const locations = objects.map((content, index) => {
    const offset = Buffer.byteLength(file)
    file += `${index + 1} 0 obj\n${content}\nendobj\n`
    return offset
  })
  const xref = Buffer.byteLength(file)
  file += `xref\n0 6\n0000000000 65535 f \n${locations.map((offset) => `${String(offset).padStart(10, '0')} 00000 n \n`).join('')}`
  file += `trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`
  return Buffer.from(file)
}

function waitForApi(page: Page, path: string, method: string) {
  return page.waitForResponse((response) => new URL(response.url()).pathname === `/api${path}` && response.request().method() === method, { timeout: 240_000 })
}

test('backend health, readiness and protected API access', async ({ request }) => {
  const health = await request.get('/api/health')
  expect(health.ok(), 'FastAPI must be listening at BACKEND_BASE_URL').toBe(true)
  expect(await health.json()).toEqual(expect.objectContaining({ status: expect.any(String), version: expect.any(String) }))
  const readiness = await request.get('/api/health/ready')
  expect(readiness.ok()).toBe(true)
  expect(await readiness.json()).toEqual(expect.objectContaining({ status: 'ok', database: true, ollama: true, chroma: true, tesseract: true }))
  const listing = await request.get('/api/documents?limit=1&offset=0')
  expect(listing.ok(), 'Configure the proxy with the backend access token').toBe(true)
})

test('ingest, chat with citations, restore, download, and delete disposable documents', async ({ page, request }) => {
  const run = Date.now().toString(36)
  const ids = new Set<string>()
  const cleanupFailures: string[] = []
  const filename = `playwright-${run}.pdf`

  async function captureIngest(method: 'upload' | 'text' | 'url', name: string) {
    const pending = waitForApi(page, `/documents/${method}`, 'POST')
    await page.getByRole('button', { name, exact: true }).click()
    const response = await pending
    expect(response.ok(), `${method} ingestion must succeed`).toBe(true)
    const result = await response.json() as IngestResult
    expect(result.document_id).toMatch(/^doc_[a-f0-9]{32}$/i)
    ids.add(result.document_id)
    return result
  }

  try {
    await page.goto('/upload')
    await page.locator('input[type=file]').setInputFiles({ name: filename, mimeType: 'application/pdf', buffer: policyPdf(run) })
    const pdf = await captureIngest('upload', 'Upload document')
    await expect(page.getByText(`${filename} was added.`)).toBeVisible()

    await page.getByRole('radio', { name: 'Paste text' }).check()
    await page.getByRole('textbox', { name: /document title/i }).fill(`Playwright text ${run}`)
    await page.getByRole('textbox', { name: /document text/i }).fill(`Disposable integration text source ${run}. Renewal starts in July.`)
    await captureIngest('text', 'Add text document')

    if (importUrl) {
      await page.getByRole('radio', { name: 'Import from URL' }).check()
      await page.getByRole('textbox', { name: 'Webpage URL' }).fill(importUrl)
      await page.getByRole('textbox', { name: /document title/i }).fill(`Playwright URL ${run}`)
      await captureIngest('url', 'Import webpage')
    } else {
      test.info().annotations.push({ type: 'limitation', description: 'URL ingestion omitted because E2E_IMPORT_URL is unset.' })
    }

    await page.getByRole('navigation').getByRole('link', { name: 'Document library' }).click()
    await expect(page.getByRole('link', { name: filename, exact: true })).toBeVisible()
    await page.getByRole('navigation').getByRole('link', { name: 'Document chat' }).click()
    await page.getByRole('combobox', { name: 'Document' }).selectOption(pdf.document_id)
    await expect(page.getByRole('heading', { name: filename })).toBeVisible()

    const ask = async (question: string) => {
      const pending = waitForApi(page, '/chat', 'POST')
      await page.getByRole('textbox', { name: 'Question' }).fill(question)
      await page.getByRole('button', { name: 'Send question' }).click()
      const response = await pending
      expect(response.ok(), 'Chat generation must succeed').toBe(true)
      return { sent: response.request().postDataJSON(), returned: await response.json() as ChatResponse }
    }
    const firstQuestion = 'How many calendar days after receipt of the invoice is the payment deadline?'
    const first = await ask(firstQuestion)
    expect(first.sent).toMatchObject({ document_id: pdf.document_id, conversation_id: null })
    expect(first.returned.response.citations?.length).toBeGreaterThan(0)
    const citation = first.returned.response.citations![0]
    expect(citation.page).toBe(1)
    await expect(page.getByRole('article', { name: 'Legal Gyaan AI answer' }).first()).toContainText(/37/)
    await page.getByRole('button', { name: 'Open citation 1, page 1' }).click()
    await expect(page.getByRole('list', { name: 'Citations for selected answer' })).toContainText(citation.quote)
    const followUp = await ask('What event starts the 37-day payment period?')
    expect(followUp.sent).toMatchObject({ document_id: pdf.document_id, conversation_id: first.returned.conversation_id })
    expect(followUp.returned.conversation_id).toBe(first.returned.conversation_id)

    const history = waitForApi(page, `/conversations/${first.returned.conversation_id}`, 'GET')
    await page.reload()
    expect((await history).ok()).toBe(true)
    await expect(page.getByRole('log')).toContainText(firstQuestion)
    await expect(page.getByRole('article', { name: 'Legal Gyaan AI answer' })).toHaveCount(2)

    const download = page.waitForEvent('download')
    await page.getByRole('button', { name: 'Download', exact: true }).click()
    expect((await download).suggestedFilename()).toBe(filename)

    await page.getByRole('navigation').getByRole('link', { name: 'Document library' }).click()
    await page.getByRole('link', { name: filename, exact: true }).click()
    await expect(page.getByRole('heading', { name: filename })).toBeVisible()
    await page.getByRole('button', { name: 'Delete', exact: true }).click()
    const deletion = waitForApi(page, `/documents/${pdf.document_id}`, 'DELETE')
    await page.getByRole('dialog').getByRole('button', { name: 'Delete document' }).click()
    expect((await deletion).ok()).toBe(true)
    ids.delete(pdf.document_id)
    await expect(page.getByRole('status').filter({ hasText: 'was deleted.' })).toContainText(filename)
    await page.goto(`/documents/${pdf.document_id}`)
    await expect(page.getByRole('alert')).toContainText(/does not exist|not found/i)
  } finally {
    for (const id of ids) {
      const response = await request.delete(`/api/documents/${id}`).catch(() => undefined)
      if (!response?.ok()) cleanupFailures.push(id)
    }
    if (cleanupFailures.length) {
      test.info().annotations.push({ type: 'cleanup', description: `Could not delete disposable IDs: ${cleanupFailures.join(', ')}` })
    }
  }
  expect(cleanupFailures, 'Dispose of the documents created by the test').toEqual([])
})

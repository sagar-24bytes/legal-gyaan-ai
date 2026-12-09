import { expect, test, type Page } from '@playwright/test'

async function expectNoHorizontalOverflow(page: Page) {
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
    await page.evaluate(() => document.documentElement.clientWidth),
  )
}

test('dashboard and navigation work when the backend is offline', async ({ page }, testInfo) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Your legal workspace' })).toBeVisible()
  await expect(page.getByRole('alert')).toContainText('Could not reach FastAPI')
  await expect(page.getByRole('heading', { name: 'System status' })).toBeVisible()
  await expectNoHorizontalOverflow(page)
  await page.screenshot({ path: testInfo.outputPath('overview.png'), fullPage: true })

  const navigation = page.getByRole('navigation', { name: 'Main navigation' })
  await navigation.getByRole('link', { name: 'Document library' }).click()
  await expect(page.getByRole('heading', { name: 'Document library' })).toBeVisible()
  await expect(page.getByRole('searchbox', { name: 'Search documents' })).toBeVisible()
  await expectNoHorizontalOverflow(page)

  await navigation.getByRole('link', { name: 'Document chat' }).click()
  await expect(page.getByRole('heading', { name: 'Document chat' })).toBeVisible()
  await expect(page.getByRole('combobox', { name: 'Document' })).toHaveValue('')
  await expect(page.getByRole('button', { name: 'New conversation' })).toBeDisabled()
  await expect(page.getByText(/substitute for professional legal advice/)).toBeVisible()
  if (testInfo.project.name !== 'desktop') {
    const navigationHeight = await navigation.evaluate((element) => element.closest('aside')!.getBoundingClientRect().height)
    expect(navigationHeight).toBeLessThan(120)
  }
  await expectNoHorizontalOverflow(page)
  await page.screenshot({ path: testInfo.outputPath('chat.png'), fullPage: true })
})

test('ingestion validates local input and handles an unsuccessful request', async ({ page }, testInfo) => {
  await page.goto('/upload')
  await page.locator('input[type=file]').setInputFiles({ name: 'unsupported.webp', mimeType: 'image/webp', buffer: Buffer.from('test') })
  await expect(page.getByRole('alert')).toContainText('Choose a PDF')
  await page.locator('input[type=file]').setInputFiles({ name: 'input.tiff', mimeType: 'image/tiff', buffer: Buffer.from('test') })
  await expect(page.getByText('input.tiff')).toBeVisible()
  await expect(page.getByText('4 B', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Remove selected file' }).click()
  await expect(page.getByText('input.tiff')).toHaveCount(0)
  await expectNoHorizontalOverflow(page)
  await page.screenshot({ path: testInfo.outputPath('file-upload.png'), fullPage: true })

  await page.getByRole('radio', { name: 'Import from URL' }).check()
  await page.getByRole('textbox', { name: 'Webpage URL' }).fill('javascript:alert(1)')
  await page.getByRole('button', { name: 'Import webpage' }).click()
  await expect(page.getByRole('alert')).toContainText('valid public HTTP or HTTPS URL')
  await page.getByRole('radio', { name: 'Paste text' }).check()
  await page.getByRole('textbox', { name: /document text/i }).fill('Playwright frontend validation.')
  await page.getByRole('button', { name: 'Add text document' }).click()
  await expect(page.getByRole('alert')).toContainText('Could not reach FastAPI')
  await expect(page.getByText(/was added/)).toHaveCount(0)
  await expectNoHorizontalOverflow(page)
})

test('keyboard can reach and operate main navigation', async ({ page }) => {
  await page.goto('/')
  await page.keyboard.press('Tab')
  await expect(page.getByRole('link', { name: 'Skip to content' })).toBeFocused()
  await page.keyboard.press('Tab')
  await expect(page.getByRole('link', { name: 'Legal Gyaan AI overview' })).toBeFocused()
  await page.keyboard.press('Tab')
  await page.keyboard.press('Tab')
  await expect(page.getByRole('navigation').getByRole('link', { name: 'Document library' })).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(page.getByRole('main')).toBeFocused()
})

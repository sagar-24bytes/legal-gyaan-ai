import { expect, it } from 'vitest'
import { countChars, hasFile, matchesDocument, safeHttpUrl, validateFile } from '../src/utils/documents'
import { pdf } from './fixtures'

it('validates each file extension supported by the service and rejects empty files', () => {
  for (const type of ['PDF', 'txt', 'png', 'jpg', 'jpeg', 'tif', 'tiff']) {
    expect(validateFile(new File(['payload'], `case.${type}`))).toBeUndefined()
  }
  expect(validateFile(new File(['payload'], 'case.webp'))).toMatch(/choose/i)
  expect(validateFile(new File([], 'case.txt'))).toMatch(/empty/i)
})

it('validates HTTP links without accepting embedded credentials', () => {
  expect(safeHttpUrl('https://example.org/terms')).toBe('https://example.org/terms')
  expect(safeHttpUrl('javascript:alert(1)')).toBeUndefined()
  expect(safeHttpUrl('https://user:secret@example.org/terms')).toBeUndefined()
  expect(safeHttpUrl('file:///private.txt')).toBeUndefined()
})

it('matches actual metadata and counts Unicode code points', () => {
  expect(matchesDocument(pdf, 'AGREEMENT')).toBe(true)
  expect(matchesDocument(pdf, 'PDF')).toBe(true)
  expect(matchesDocument(pdf, 'nda')).toBe(false)
  expect(countChars('⚖️🏛')).toBe(3)
  expect(hasFile('txt')).toBe(true)
  expect(hasFile('text')).toBe(false)
})

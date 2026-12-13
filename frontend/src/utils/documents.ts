import type { DocumentMetadata } from '../types/api'

const typeLabels: Record<string, string> = {
  pdf: 'PDF', txt: 'Text file', text: 'Pasted text', image: 'Image', url: 'Webpage',
}

function positiveInt(value: string | undefined, fallback: number) {
  const number = Number(value)
  return Number.isSafeInteger(number) && number > 0 ? number : fallback
}

export const uploadExtensions = ['.pdf', '.txt', '.png', '.jpg', '.jpeg', '.tif', '.tiff']
export const maxUploadMb = positiveInt(import.meta.env.VITE_MAX_UPLOAD_MB, 10)
export const maxPasteChars = positiveInt(import.meta.env.VITE_MAX_PASTE_CHARS, 100_000)
export const maxQuestionChars = Math.min(1000, positiveInt(import.meta.env.VITE_MAX_QUESTION_CHARS, 1000))
export const countChars = (value: string) => [...value].length
export const nameOf = (document: Pick<DocumentMetadata, 'title' | 'source_name'>) => document.title || document.source_name
export const typeOf = (type: string) => typeLabels[type] || type
export const chatPath = (id: string) => `/chat?document=${encodeURIComponent(id)}`
export const hasFile = (type: string) => ['pdf', 'txt', 'image'].includes(type)

export function safeHttpUrl(value: string | null | undefined) {
  try {
    const url = new URL(value || '')
    if (['https:', 'http:'].includes(url.protocol) && !url.username && !url.password) return url.href
  } catch { /* Invalid or absent URL. */ }
  return undefined
}

export function validateFile(file: File) {
  if (!uploadExtensions.some((extension) => file.name.toLowerCase().endsWith(extension))) {
    return 'Choose a PDF, TXT, PNG, JPEG, or TIFF file.'
  }
  if (!file.size) return 'The selected file is empty.'
  if (file.size > maxUploadMb * 1024 * 1024) return `Choose a file that is ${maxUploadMb} MB or smaller.`
}

export function formatSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`
}

const dateFormatter = new Intl.DateTimeFormat(undefined, { year: 'numeric', month: 'short', day: 'numeric' })

export function formatDate(value: string) {
  const iso = value.includes('T') && !/(Z|[+-]\d{2}:?\d{2})$/i.test(value) ? `${value}Z` : value
  const date = new Date(iso)
  return Number.isNaN(date.getTime()) ? undefined : dateFormatter.format(date)
}

export function matchesDocument(document: DocumentMetadata, query: string) {
  return [document.title, document.source_name, document.url, typeOf(document.source_type)]
    .some((value) => value?.toLocaleLowerCase().includes(query.toLocaleLowerCase()))
}

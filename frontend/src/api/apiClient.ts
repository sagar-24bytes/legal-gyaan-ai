const userMessages: Record<string, string> = {
  BACKEND_UNREACHABLE: 'Could not reach FastAPI. Check that it is running and try again.',
  UNAUTHORIZED: 'The backend rejected access. Check that the server-side proxy has the correct access token.',
  RATE_LIMITED: 'Too many requests. Wait a moment before trying again.',
  LLM_UNAVAILABLE: 'The document assistant is unavailable. Check Ollama and the model configured on the backend.',
  INTERNAL_ERROR: 'The backend could not complete this request. Try again or check the backend logs.',
}

export class ApiError extends Error {
  constructor(message: string, public readonly status: number, public readonly code?: string) {
    super(message)
    this.name = 'ApiError'
  }
}

export async function apiRequest(path: string, options?: RequestInit): Promise<Response> {
  let response: Response
  try {
    response = await fetch(`/api${path}`, { ...options, credentials: 'same-origin', cache: 'no-store' })
  } catch (cause) {
    if (options?.signal?.aborted) throw cause
    throw new ApiError(userMessages.BACKEND_UNREACHABLE, 0, 'BACKEND_UNREACHABLE')
  }

  if (!response.ok) {
    const body = await response.json().catch(() => undefined)
    const code = typeof body?.error?.code === 'string' ? body.error.code : undefined
    const message = typeof body?.error?.message === 'string' ? body.error.message : undefined
    const safeMessage = response.status >= 500 && response.status !== 502
      ? 'The backend could not complete this request. Try again in a moment.'
      : message
    const statusMessage = response.status === 401 || response.status === 403 ? userMessages.UNAUTHORIZED : undefined
    throw new ApiError((code && userMessages[code]) || statusMessage || safeMessage ||
      `The request failed (HTTP ${response.status}). Please try again.`, response.status, code)
  }

  return response
}

export async function apiJson<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await apiRequest(path, options)
  try {
    return await response.json() as T
  } catch (cause) {
    if (options?.signal?.aborted) throw cause
    throw new ApiError('The backend returned an unreadable response. Check the API proxy settings.', response.status)
  }
}

export function postJson(body: object): RequestInit {
  return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

export function errorMessage(error: unknown) {
  return error instanceof ApiError ? error.message : 'Something went wrong. Please try again.'
}

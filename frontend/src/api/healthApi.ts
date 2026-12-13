import type { HealthResponse, ReadinessResponse } from '../types/api'
import { apiJson } from './apiClient'

export const healthApi = {
  connection: (signal?: AbortSignal) => apiJson<HealthResponse>('/health', { signal }),
  readiness: (signal?: AbortSignal) => apiJson<ReadinessResponse>('/health/ready', { signal }),
}

import { createContext, useContext } from 'react'
import { useResource } from '../hooks/useResource'
import type { HealthResponse, ReadinessResponse } from '../types/api'

interface Workspace {
  revision: number
  refreshDocuments: () => void
  connection: ReturnType<typeof useResource<HealthResponse>>
  readiness: ReturnType<typeof useResource<ReadinessResponse>>
  refreshHealth: () => void
}

export const WorkspaceContext = createContext<Workspace | null>(null)

export function useWorkspace() {
  const workspace = useContext(WorkspaceContext)
  if (!workspace) throw new Error('Workspace provider is missing.')
  return workspace
}

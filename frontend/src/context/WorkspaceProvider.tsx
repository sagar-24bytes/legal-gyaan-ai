import { useCallback, useEffect, useState, type ReactNode } from 'react'
import { healthApi } from '../api/healthApi'
import { useResource } from '../hooks/useResource'
import { WorkspaceContext } from './workspace'

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const [revision, setRevision] = useState(0)
  const [healthRevision, setHealthRevision] = useState(0)
  const refreshDocuments = useCallback(() => setRevision((version) => version + 1), [])
  const refreshHealth = useCallback(() => setHealthRevision((version) => version + 1), [])
  const connection = useResource(healthApi.connection, healthRevision)
  const readiness = useResource(healthApi.readiness, healthRevision)

  useEffect(() => {
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') refreshHealth()
    }, 60_000)
    return () => window.clearInterval(timer)
  }, [refreshHealth])

  return (
    <WorkspaceContext.Provider value={{ revision, refreshDocuments, connection, readiness, refreshHealth }}>
      {children}
    </WorkspaceContext.Provider>
  )
}

import { useEffect, useState } from 'react'

type Result<T> = { data: T; error?: never } | { data?: never; error: unknown }
type Loader<T> = (signal: AbortSignal) => Promise<T>

export function useResource<T>(load: Loader<T>, revision = 0, enabled = true) {
  const [result, setResult] = useState<{ load: Loader<T>; revision: number; value: Result<T> }>()
  useEffect(() => {
    if (!enabled) return
    const controller = new AbortController()
    load(controller.signal).then(
      (data) => { if (!controller.signal.aborted) setResult({ load, revision, value: { data } }) },
      (error: unknown) => { if (!controller.signal.aborted) setResult({ load, revision, value: { error } }) },
    )
    return () => controller.abort()
  }, [load, revision, enabled])

  const value = enabled && result?.load === load && result.revision === revision ? result.value : undefined
  return { data: value?.data, error: value?.error, loading: enabled && !value }
}

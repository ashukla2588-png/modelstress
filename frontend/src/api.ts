import { useEffect, useState } from 'react'

export type Status = 'correct' | 'incorrect' | 'abstention' | 'empty_response' | 'api_error' | 'rate_limited' | 'pending'
export interface Page<T> { total: number; limit: number; offset: number; items: T[] }
export interface Coverage { total: number; development: number; research_test_locked: number }
export interface ImageRecord { id: string; original_id: string; category: string; transformation: string; severity: number; question: string }
export interface Progress { planned: number; completed: number; pending: number; rate_limited: number; api_errors: number; correct: number; incorrect: number; abstentions: number; empty_responses: number }
export interface Experiment { id: string; provider: string; requested_model: string | null; max_output_tokens: number | null; settings: Record<string, number>; progress: Progress; spending_usd: number | null }
export interface Evaluation { experiment_id: string; case_id: string; image_id: string; status: Status; model: string | null; expected_answer: string | null; answer: string | null; completion_tokens: number | null; reasoning_tokens: number | null; response_time_seconds: number | null; cached: boolean }
export interface Accuracy extends Progress { severity: number; accuracy: number | null; accuracy_lo: number | null; accuracy_hi: number | null }
export type Usage = Record<'completion_tokens' | 'reasoning_tokens' | 'response_time_seconds', { count: number; mean: number | null }>
export interface Budget { experiment_id: string; max_output_tokens: number; by_severity: Accuracy[]; usage: Usage }
export interface Paired { severity: number; pairs: number; gains: number; losses: number; effect_pp: number | null; ci_low_pp: number | null; ci_high_pp: number | null; exact_mcnemar_p: number | null }
export interface Readiness { labeled_observations: number; unique_sources: number; class_balance: Record<string, number>; by_category: Record<string, number>; by_transformation: Record<string, number>; source_partitions: Record<string, number>; research_test_locked: boolean; predictor_trained: boolean }
export interface Histogram { count: number; edges: number[]; counts: number[] }

export function endpoint(path: string, params: Record<string, string | number> = {}) {
  const query = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) if (value !== '') query.set(key, String(value))
  return `/api${path}${query.size ? '?' + query.toString() : ''}`
}
export const imageUrl = (id: string) => endpoint(`/dataset/${encodeURIComponent(id)}/image`)

export function useApi<T>(url: string | null) {
  const [attempt, retry] = useState(0)
  const [state, setState] = useState<{ url: string; attempt: number; data?: T; error?: string }>()
  useEffect(() => {
    if (!url) return
    const controller = new AbortController()
    const timeout = window.setTimeout(() => {
      controller.abort()
      setState({ url, attempt, error: 'The local backend timed out. Try again.' })
    }, 15_000)
    async function load() {
      try {
        const response = await fetch(url!, { signal: controller.signal, headers: { Accept: 'application/json' } })
        if (!response.ok) throw new Error(response.status === 404
          ? 'This resource is not available in the local index.'
          : 'The backend could not serve this request. Check that FastAPI is running.')
        if (!response.headers.get('content-type')?.includes('application/json')) {
          throw new Error('The local API did not return JSON. Check the proxy and backend.')
        }
        const data: T = await response.json()
        if (!controller.signal.aborted) setState({ url: url!, attempt, data })
      } catch (error) {
        if (!controller.signal.aborted) setState({ url: url!, attempt, error: error instanceof TypeError
          ? 'Cannot connect to the local backend. Start FastAPI and try again.'
          : (error as Error).message })
      } finally { window.clearTimeout(timeout) }
    }
    void load()
    return () => { window.clearTimeout(timeout); controller.abort() }
  }, [url, attempt])
  const current = state?.url === url && state.attempt === attempt ? state : undefined
  return { data: current?.data, error: current?.error, loading: Boolean(url && !current), retry: () => retry(n => n + 1) }
}

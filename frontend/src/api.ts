import { useCallback, useEffect, useState } from 'react'

const endpoint = '/api/v1'
export const tokenKey = 'visitrack-session'

export class ApiError extends Error {
  constructor(message: string, readonly code?: string) { super(message) }
}

export function headers(input?: HeadersInit) {
  const result = new Headers(input)
  const token = sessionStorage.getItem(tokenKey)
  if (token) result.set('Authorization', `Bearer ${token}`)
  return result
}

export async function request(path: string, init: RequestInit = {}) {
  const response = await fetch(endpoint + path, { ...init, headers: headers(init.headers) })
  if (response.status === 401 && path !== '/auth/admin/login' && sessionStorage.getItem(tokenKey)) {
    sessionStorage.removeItem(tokenKey)
    window.dispatchEvent(new Event('visitrack-expired'))
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = body?.detail
    const message = Array.isArray(detail) ? detail.map((item) => item.msg).join('. ') : detail?.message ?? detail
    throw new ApiError(typeof message === 'string' ? message : `Request failed (${response.status}). Try again.`, detail?.code)
  }
  return response
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await request(path, init)
  return response.status === 204 ? undefined as T : response.json()
}

export function send<T>(path: string, body?: unknown, method = 'POST') {
  const isForm = body instanceof FormData
  return api<T>(path, {
    method, headers: isForm || body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: isForm ? body : body === undefined ? undefined : JSON.stringify(body),
  })
}

export function useResource<T>(path: string | null) {
  const [data, setData] = useState<T>()
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(Boolean(path))
  const [version, setVersion] = useState(0)
  const reload = useCallback(() => setVersion((value) => value + 1), [])
  useEffect(() => {
    if (!path) return
    const controller = new AbortController()
    setLoading(true)
    setError('')
    api<T>(path, { signal: controller.signal })
      .then((value) => { if (!controller.signal.aborted) setData(value) })
      .catch((err: Error) => { if (!controller.signal.aborted) setError(err.message) })
      .finally(() => { if (!controller.signal.aborted) setLoading(false) })
    return () => controller.abort()
  }, [path, version])
  return { data, error, loading, reload }
}

export type Person = {
  id: string; display_name: string; employee_id: string | null; is_active: boolean; consent_at: string | null;
  needs_reenrollment: boolean; training_opt_in: boolean
}
export type EventRow = {
  id: string; person: string; employee_id: string | null; user_id: string; action: string; timestamp: string; model: string | null
}
export type Dataset = {
  id: string; name: string; source: string; purpose: string; notes: string; hash: string;
  images: number; identities: number; aligned: number; preprocessed?: boolean;
  rejected: Record<string, number>; histogram: Record<string, number>; split: Record<string, string[]> | null;
  split_error?: string; samples: { id: number; identity: string; aligned: boolean }[]
}
export type Score = {
  eer: number; roc_auc: number; thresholds: number[]; far: number[]; frr: number[];
  tar_at_far_1e2: number; tar_at_far_1e3: number; recommended_threshold: number;
  operating_far: number; operating_frr: number; n_genuine_pairs: number; n_impostor_pairs: number;
}
export type Evaluation = { protocol: string; baseline: Score; candidate: Score; strategy: string; synthetic: boolean }
export type JobResult = {
  checkpoint?: string; test?: Score; baseline?: Score; eer_delta?: number; synthetic?: boolean;
  candidate?: Score; protocol?: string; needs_reenrollment?: number; dataset_hash?: string
}
export type JobEvent = {
  event?: string; epoch?: number; loss?: number; accuracy?: number; lr?: number;
  images_per_second?: number; eta_seconds?: number; validation?: Score; baseline_eer?: number;
  user_id?: string; status?: string; progress?: number
}
export type Job = {
  id: string; name: string; kind: string; status: string; progress: number; created_at: string;
  error: string | null; resumable: boolean; result: JobResult | null;
  logs?: string; events?: JobEvent[]
}
export type SystemInfo = {
  model: string; threshold: number; timezone: string; mock: boolean; ml_available: boolean;
  weights_ready: boolean; device: string; free_bytes: number; disk_total_bytes: number; python: string;
  platform: string; available_ram_bytes: number | null; vram_bytes: number | null; suggested_batch_size: number
}
export type Quality = {
  box: [number, number, number, number] | null; frame_size: [number, number]; reasons: string[];
  accepted?: boolean; preview?: string
}
export type Result = {
  status: string; message?: string; display_name?: string; timestamp?: string; quality?: Quality;
  challenge?: string; count?: number
}

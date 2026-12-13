import type { PipelineResult, AlgorithmMeta, Category, GenericInspect, GenericResult, ImageRecord, InspectResult, Params, ProcessResult, RegionResult, StepsResult } from '../types/api'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`/api${path}`, init)
  } catch (e) {
    if ((e as Error).name === 'AbortError') throw e
    throw new ApiError(0, 'Cannot reach the VisionLab backend. Start it on port 8000 (see README) and reload.')
  }
  if (!res.ok) {
    let detail = `Request failed (${res.status}).`
    try {
      const body = await res.json()
      if (typeof body.detail === 'string') detail = body.detail
      else if (Array.isArray(body.detail)) detail = body.detail.map((d: { msg: string }) => d.msg).join('; ')
    } catch { /* non-JSON error body */ }
    throw new ApiError(res.status, detail)
  }
  return res.json() as Promise<T>
}

const json = (body: unknown, signal?: AbortSignal): RequestInit => ({
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
})

export const api = {
  health: () => request<{ status: string; implemented: number; total: number }>('/health'),
  categories: () => request<Category[]>('/categories'),
  algorithms: () => request<AlgorithmMeta[]>('/algorithms'),
  algorithm: (id: string) => request<AlgorithmMeta>(`/algorithms/${id}`),
  samples: () => request<ImageRecord[]>('/samples'),
  imageInfo: (id: string) => request<ImageRecord>(`/images/${id}/info`),
  upload(file: File): Promise<ImageRecord> {
    const fd = new FormData()
    fd.append('file', file)
    return request<ImageRecord>('/images', { method: 'POST', body: fd })
  },
  process: (algo: string, image_id: string, params: Params, signal?: AbortSignal) =>
    request<ProcessResult>(`/algorithms/${algo}/process`, json({ image_id, params }, signal)),
  processGeneric: (algo: string, image_id: string, params: Params, signal?: AbortSignal) =>
    request<GenericResult>(`/algorithms/${algo}/process`, json({ image_id, params }, signal)),
  steps: (algo: string, image_id: string, params: Params, x0: number, y0: number, width: number, height: number, signal?: AbortSignal) =>
    request<StepsResult>(`/algorithms/${algo}/steps`, json({ image_id, params, x0, y0, width, height }, signal)),
  inspectGeneric: (algo: string, image_id: string, params: Params, x: number, y: number, signal?: AbortSignal) =>
    request<GenericInspect>(`/algorithms/${algo}/inspect`, json({ image_id, params, x, y }, signal)),
  runPipeline: (image_id: string, steps: { algorithm: string; params: Params }[], signal?: AbortSignal) =>
    request<PipelineResult>('/pipeline/run', json({ image_id, steps }, signal)),
  inspect: (algo: string, image_id: string, params: Params, x: number, y: number, signal?: AbortSignal) =>
    request<InspectResult>(`/algorithms/${algo}/inspect`, json({ image_id, params, x, y }, signal)),
  region: (algo: string, image_id: string, params: Params, x0: number, y0: number, width: number, height: number, signal?: AbortSignal) =>
    request<RegionResult>(`/algorithms/${algo}/region`, json({ image_id, params, x0, y0, width, height }, signal)),
}

export const imageUrl = (id: string) => `/api/images/${id}.png`

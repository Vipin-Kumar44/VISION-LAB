/** Saved pipelines (algorithm + parameters per step). Configuration only; pixel data is never stored. */
import { dbp } from './db'
import type { Params } from '../types/api'

export interface SavedPipeline {
  id: string
  name: string
  steps: { algorithm: string; params: Params }[]
  createdAt: string
}

export async function listPipelines(): Promise<SavedPipeline[]> {
  const all = (await (await dbp()).getAll('pipelines')) as SavedPipeline[]
  return all.sort((a, b) => b.createdAt.localeCompare(a.createdAt))
}
export async function savePipeline(p: SavedPipeline): Promise<void> { await (await dbp()).put('pipelines', p) }
export async function deletePipeline(id: string): Promise<void> { await (await dbp()).delete('pipelines', id) }

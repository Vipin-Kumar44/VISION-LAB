/**
 * Saved experiments live in IndexedDB. Only the *configuration* is stored - algorithm,
 * parameters, image reference and a few metrics - never pixel arrays.
 * Uploaded images are server-side temporary files, so only bundled samples can be re-opened
 * automatically; for uploads we keep the file name as a reminder.
 */
import { dbp } from './db'
import type { Params } from '../types/api'

export interface SavedExperiment {
  id: string
  name: string
  algorithm: string
  algorithmName: string
  params: Params
  imageRef: { kind: 'sample' | 'upload'; id: string; name: string; width: number; height: number }
  metrics: { mean_abs_difference: number | null; ssim: number | null; processing_time_ms: number }
  createdAt: string
}

export async function listExperiments(): Promise<SavedExperiment[]> {
  const all = (await (await dbp()).getAll('experiments')) as SavedExperiment[]
  return all.sort((a, b) => b.createdAt.localeCompare(a.createdAt))
}
export async function saveExperiment(e: SavedExperiment): Promise<void> { await (await dbp()).put('experiments', e) }
export async function getExperiment(id: string): Promise<SavedExperiment | undefined> { return (await dbp()).get('experiments', id) }
export async function deleteExperiment(id: string): Promise<void> { await (await dbp()).delete('experiments', id) }

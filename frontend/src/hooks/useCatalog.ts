import { useEffect, useState } from 'react'
import { api } from '../services/api'
import type { AlgorithmMeta, Category } from '../types/api'

let cache: { algos: AlgorithmMeta[]; cats: Category[] } | null = null

/** Loads the registry once per page-load. The frontend never hard-codes the algorithm list. */
export function useCatalog() {
  const [data, setData] = useState(cache)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    if (cache) return
    Promise.all([api.algorithms(), api.categories()])
      .then(([algos, cats]) => { cache = { algos, cats }; setData(cache) })
      .catch((e: Error) => setError(e.message))
  }, [])
  return { algos: data?.algos ?? [], cats: data?.cats ?? [], loading: !data && !error, error }
}

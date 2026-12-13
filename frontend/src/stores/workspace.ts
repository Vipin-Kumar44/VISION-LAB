import { create } from 'zustand'
import { api } from '../services/api'
import type { AlgorithmMeta, ImageRecord, InspectResult, Params, ProcessResult } from '../types/api'

export type Mode = 'learn' | 'experiment'

interface WorkspaceState {
  algo: AlgorithmMeta | null
  mode: Mode
  image: ImageRecord | null
  params: Params
  result: ProcessResult | null
  status: 'idle' | 'loading' | 'error'
  error: string | null
  selected: { x: number; y: number } | null
  inspect: InspectResult | null
  inspectError: string | null
  init: (algo: AlgorithmMeta, initialParams?: Params) => void
  setMode: (m: Mode) => void
  setImage: (rec: ImageRecord) => void
  setParams: (patch: Params, immediate?: boolean) => void
  select: (x: number, y: number) => void
}

// Module-level request bookkeeping: each new request cancels the previous one, and a
// response is applied only if it still belongs to the latest request (stale protection).
let runSeq = 0
let runCtrl: AbortController | null = null
let detailSeq = 0
let detailCtrl: AbortController | null = null
let debounce: ReturnType<typeof setTimeout> | null = null

export const defaultParams = (algo: AlgorithmMeta): Params =>
  Object.fromEntries(algo.params.map((p) => [p.id, p.default]))

export const useWorkspace = create<WorkspaceState>((set, get) => {
  async function fetchDetails() {
    const { algo, image, params, selected, result } = get()
    if (!algo || !image || !selected || !result) return
    detailCtrl?.abort()
    const ctrl = (detailCtrl = new AbortController())
    const mine = ++detailSeq
    try {
      const ins = algo.supports_pixel_inspector ? await api.inspect(algo.id, image.id, params, selected.x, selected.y, ctrl.signal) : null
      if (mine !== detailSeq) return
      set({ inspect: ins, inspectError: null })
    } catch (e) {
      if ((e as Error).name === 'AbortError' || mine !== detailSeq) return
      set({ inspectError: (e as Error).message })
    }
  }

  async function run() {
    const { algo, image, params } = get()
    if (!algo || !image) return
    runCtrl?.abort()
    const ctrl = (runCtrl = new AbortController())
    const mine = ++runSeq
    set({ status: 'loading', error: null })
    try {
      const res = await api.process(algo.id, image.id, params, ctrl.signal)
      if (mine !== runSeq) return
      const sel = get().selected
      const inside = sel && sel.x < res.input_metadata.width && sel.y < res.input_metadata.height
      set({
        result: res, status: 'idle', error: null,
        selected: inside ? sel : { x: Math.floor(res.input_metadata.width / 2), y: Math.floor(res.input_metadata.height / 2) },
      })
      void fetchDetails()
    } catch (e) {
      if ((e as Error).name === 'AbortError' || mine !== runSeq) return
      set({ status: 'error', error: e instanceof Error ? e.message : String(e) })
    }
  }

  return {
    algo: null, mode: 'learn', image: null, params: {}, result: null, status: 'idle', error: null,
    selected: null, inspect: null, inspectError: null,

    init: (algo, initialParams) => {
      runCtrl?.abort(); detailCtrl?.abort(); runSeq++; detailSeq++
      set({ algo, params: { ...defaultParams(algo), ...(initialParams ?? {}) }, image: null, result: null,
        status: 'idle', error: null, selected: null, inspect: null, inspectError: null })
    },
    setMode: (mode) => set({ mode }),
    setImage: (image) => {
      set({ image, result: null, selected: null, inspect: null })
      void run()
    },
    setParams: (patch, immediate = false) => {
      set({ params: { ...get().params, ...patch } })
      if (debounce) clearTimeout(debounce)
      if (immediate) void run()
      else debounce = setTimeout(() => void run(), 220)
    },
    select: (x, y) => {
      set({ selected: { x, y } })
      void fetchDetails()
    },
  }
})

import { create } from 'zustand'
import { api } from '../services/api'
import type { AlgorithmMeta, GenericInspect, GenericResult, ImageRecord, Params } from '../types/api'
import { defaultParams, type Mode } from './workspace'

interface GenericState {
  algo: AlgorithmMeta | null
  mode: Mode
  image: ImageRecord | null
  params: Params
  result: GenericResult | null
  status: 'idle' | 'loading' | 'error'
  error: string | null
  selected: { x: number; y: number } | null
  inspect: GenericInspect | null
  inspectError: string | null
  stage: number
  init: (algo: AlgorithmMeta, initialParams?: Params) => void
  setMode: (m: Mode) => void
  setImage: (rec: ImageRecord) => void
  setParams: (patch: Params, immediate?: boolean) => void
  select: (x: number, y: number) => void
  setStage: (i: number) => void
}

// A response is applied only if it still belongs to the latest request (stale-response protection).
let runSeq = 0
let runCtrl: AbortController | null = null
let detailSeq = 0
let detailCtrl: AbortController | null = null
let debounce: ReturnType<typeof setTimeout> | null = null

export const useGeneric = create<GenericState>((set, get) => {
  async function fetchInspect() {
    const { algo, image, params, selected, result } = get()
    if (!algo || !image || !selected || !result || !algo.supports_pixel_inspector) return
    detailCtrl?.abort()
    const ctrl = (detailCtrl = new AbortController())
    const mine = ++detailSeq
    try {
      const ins = await api.inspectGeneric(algo.id, image.id, params, selected.x, selected.y, ctrl.signal)
      if (mine !== detailSeq) return
      set({ inspect: ins, inspectError: null })
    } catch (e) {
      if ((e as Error).name === 'AbortError' || mine !== detailSeq) return
      set({ inspectError: e instanceof Error ? e.message : String(e) })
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
      const res = await api.processGeneric(algo.id, image.id, params, ctrl.signal)
      if (mine !== runSeq) return
      const sel = get().selected
      const inside = sel && sel.x < res.input_metadata.width && sel.y < res.input_metadata.height
      set({
        result: res, status: 'idle', error: null,
        stage: Math.min(get().stage, Math.max(0, res.stages.length - 1)),
        selected: inside ? sel : { x: Math.floor(res.input_metadata.width / 2), y: Math.floor(res.input_metadata.height / 2) },
      })
      void fetchInspect()
    } catch (e) {
      if ((e as Error).name === 'AbortError' || mine !== runSeq) return
      // keep the previous result visible but flag the error, so parameters can be corrected
      set({ status: 'error', error: e instanceof Error ? e.message : String(e) })
    }
  }

  return {
    algo: null, mode: 'learn', image: null, params: {}, result: null, status: 'idle', error: null,
    selected: null, inspect: null, inspectError: null, stage: 0,
    init: (algo, initialParams) => {
      runCtrl?.abort(); detailCtrl?.abort(); runSeq++; detailSeq++
      set({ algo, params: { ...defaultParams(algo), ...(initialParams ?? {}) }, image: null, result: null, status: 'idle',
        error: null, selected: null, inspect: null, inspectError: null, stage: 0 })
    },
    setMode: (mode) => set({ mode }),
    setImage: (image) => { set({ image, result: null, selected: null, inspect: null, stage: 0 }); void run() },
    setParams: (patch, immediate = false) => {
      set({ params: { ...get().params, ...patch } })
      if (debounce) clearTimeout(debounce)
      if (immediate) void run()
      else debounce = setTimeout(() => void run(), 220)
    },
    select: (x, y) => { set({ selected: { x, y } }); void fetchInspect() },
    setStage: (stage) => set({ stage }),
  }
})

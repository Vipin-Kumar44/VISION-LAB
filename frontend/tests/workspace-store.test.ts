import { beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../src/services/api'
import { useWorkspace } from '../src/stores/workspace'
import type { AlgorithmMeta, ProcessResult } from '../src/types/api'

const algo = { id: 'gaussian_blur', name: 'Gaussian Blur', params: [
  { id: 'kernel_size', default: 5 }, { id: 'sigma_x', default: 1 }], supports_pixel_inspector: false, supports_region_animation: false } as unknown as AlgorithmMeta
const image = { id: 'sample-x', width: 10, height: 10 } as never

const fakeResult = (k: number): ProcessResult => ({ parameters: { kernel_size: k }, input_metadata: { width: 10, height: 10, channels: 1, dtype: 'uint8', channel_names: ['Gray'] } } as unknown as ProcessResult)

describe('workspace store request handling', () => {
  beforeEach(() => { vi.restoreAllMocks(); vi.useFakeTimers(); useWorkspace.getState().init(algo) })

  it('ignores a stale slow response that arrives after a newer one', async () => {
    const resolvers: Record<number, (r: ProcessResult) => void> = {}
    vi.spyOn(api, 'process').mockImplementation((_a, _i, params) => new Promise((res) => { resolvers[Number(params.kernel_size)] = res }))
    useWorkspace.getState().setImage(image)             // request #1 (k=5)
    useWorkspace.getState().setParams({ kernel_size: 9 }, true)   // request #2 supersedes it
    resolvers[9](fakeResult(9))
    await vi.advanceTimersByTimeAsync(0)
    resolvers[5](fakeResult(5))                          // slow, stale response arrives last
    await vi.advanceTimersByTimeAsync(0)
    expect(useWorkspace.getState().result?.parameters.kernel_size).toBe(9)
    expect(useWorkspace.getState().status).toBe('idle')
  })

  it('debounces rapid parameter edits into one request', async () => {
    const spy = vi.spyOn(api, 'process').mockResolvedValue(fakeResult(7))
    useWorkspace.getState().init(algo)
    useWorkspace.setState({ image })
    const { setParams } = useWorkspace.getState()
    setParams({ kernel_size: 3 }); setParams({ kernel_size: 5 }); setParams({ kernel_size: 7 })
    await vi.advanceTimersByTimeAsync(400)
    expect(spy).toHaveBeenCalledTimes(1)
    expect(spy.mock.calls[0][2]).toMatchObject({ kernel_size: 7 })
  })

  it('surfaces backend errors and keeps working afterwards', async () => {
    vi.spyOn(api, 'process').mockRejectedValueOnce(new Error('boom')).mockResolvedValueOnce(fakeResult(5))
    useWorkspace.setState({ image })
    useWorkspace.getState().setParams({ kernel_size: 5 }, true)
    await vi.advanceTimersByTimeAsync(0)
    expect(useWorkspace.getState().status).toBe('error')
    expect(useWorkspace.getState().error).toBe('boom')
    useWorkspace.getState().setParams({ kernel_size: 7 }, true)
    await vi.advanceTimersByTimeAsync(0)
    expect(useWorkspace.getState().status).toBe('idle')
  })
})

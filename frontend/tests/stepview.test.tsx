import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { vi } from 'vitest'
import { NumberGrid } from '../src/components/common/NumberGrid'
import { StepView } from '../src/components/generic/StepView'
import { api } from '../src/services/api'
import type { AlgorithmMeta, StepsResult } from '../src/types/api'

const px = (v: number) => [v]
const grid = [[px(10), px(200)], [px(30), px(255)]]

describe('NumberGrid', () => {
  it('prints the numbers in numbers view and nothing in image view', () => {
    const { rerender, container } = render(<NumberGrid values={grid} view="numbers" channel={0} cell={30} label="g" />)
    expect(screen.getByText('200')).toBeInTheDocument()
    rerender(<NumberGrid values={grid} view="image" channel={0} cell={30} label="g" />)
    expect(screen.queryByText('200')).toBeNull()
    expect((container.querySelectorAll('[title^="value"]')[1] as HTMLElement).style.backgroundColor).toBe('rgb(200, 200, 200)')
  })
  it('shows the selected channel as the number and the real colour in image view', () => {
    const rgb = [[[255, 0, 0], [10, 20, 30]]]
    const { rerender, container } = render(<NumberGrid values={rgb} view="numbers" channel={1} cell={30} label="g" />)
    expect(screen.getByText('0')).toBeInTheDocument(); expect(screen.getByText('20')).toBeInTheDocument()
    rerender(<NumberGrid values={rgb} view="image" channel={1} cell={30} label="g" />)
    expect((container.querySelector('[title^="R255"]') as HTMLElement).style.backgroundColor).toBe('rgb(255, 0, 0)')
  })
  it('marks cells not computed yet and cells of unknown value', () => {
    render(<NumberGrid values={grid} view="numbers" channel={0} cell={30} label="g" done={(r, c) => r === 0 && c === 0} known={[[true, true], [true, false]]} />)
    expect(screen.getByText('10')).toBeInTheDocument()
    expect(screen.queryByText('200')).toBeNull(); expect(screen.queryByText('255')).toBeNull()
    expect(screen.getAllByTitle('not computed yet')).toHaveLength(3)
  })
})

const algo = { id: 'mean_filter', name: 'Mean', step_mode: 'window' } as unknown as AlgorithmMeta
const mk = (mode: 'window' | 'static'): StepsResult => ({
  mode, algorithm: 'mean_filter', region: { x0: 0, y0: 0, width: 2, height: 1 }, channel_names_input: ['Gray'], channel_names_output: ['Gray'],
  output: [[[7], [8]]], notices: [], same_size: true, window: mode === 'window' ? { kh: 3, kw: 3 } : null, verified_all: true,
  input: { x0: -1, y0: -1, values: Array.from({ length: 3 }, () => [[1], [2], [3], [4]]), outside: Array.from({ length: 3 }, (_, r) => [r === 0, r === 0, false, false]), known: Array.from({ length: 3 }, () => [true, true, true, true]), border: 'reflect101' },
  steps: mode === 'window' ? [
    { x: 0, y: 0, wx: -1, wy: -1, pixel_in: [5], pixel_out: [7], lines: ['Gray: S = 6.5 → 7'], tables: [{ title: 'Window A', matrix: [[1, 2, 3]], fmt: 'd' }], verified: true },
    { x: 1, y: 0, wx: 0, wy: -1, pixel_in: [6], pixel_out: [8], lines: ['Gray: S = 7.6 → 8'], tables: [], verified: true },
  ] : [],
})
const props = { algo, imageId: 'a'.repeat(32), params: {}, selected: { x: 0, y: 0 }, inSize: { width: 10, height: 10 }, outSize: { width: 10, height: 10 }, onSelect: vi.fn() }

describe('StepView', () => {
  afterEach(() => vi.restoreAllMocks())
  it('steps one position per click, fills the output as it goes, and Run all completes it', async () => {
    const spy = vi.spyOn(api, 'steps').mockResolvedValue(mk('window'))
    render(<StepView {...props} />)
    await waitFor(() => expect(screen.getByText('position 1 / 2')).toBeInTheDocument())
    expect(spy).toHaveBeenCalledWith('mean_filter', 'a'.repeat(32), {}, 0, 0, 6, 6, expect.anything())
    expect(screen.getByText('Gray: S = 6.5 → 7')).toBeInTheDocument()
    expect(screen.getAllByTitle('not computed yet')).toHaveLength(1)           // the second output cell is still empty
    fireEvent.click(screen.getByRole('button', { name: /Next position/ }))
    expect(screen.getByText('position 2 / 2')).toBeInTheDocument()
    expect(screen.getByText('Gray: S = 7.6 → 8')).toBeInTheDocument()
    expect(screen.queryAllByTitle('not computed yet')).toHaveLength(0)
    fireEvent.click(screen.getByRole('button', { name: 'Restart' }))
    expect(screen.getByText('position 1 / 2')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /Run all/ }))
    expect(screen.queryAllByTitle('not computed yet')).toHaveLength(0)
    expect(screen.getByText(/all 2 positions done/)).toBeInTheDocument()
  })
  it('switches input and output between numbers and pixels independently', async () => {
    vi.spyOn(api, 'steps').mockResolvedValue(mk('window'))
    render(<StepView {...props} />)
    await waitFor(() => screen.getByText('position 1 / 2'))
    expect(screen.getAllByText('4').length).toBeGreaterThan(0)
    fireEvent.click(screen.getAllByRole('radio', { name: 'Image' })[0])           // input -> pixels
    expect(screen.queryAllByText('4')).toHaveLength(0)
    expect(screen.getByText('7')).toBeInTheDocument()                             // output still numbers
    fireEvent.click(screen.getAllByRole('radio', { name: 'Image' })[1])
    expect(screen.queryByText('7')).toBeNull()
  })
  it('auto-play advances on a timer and stops at the end', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    vi.spyOn(api, 'steps').mockResolvedValue(mk('window'))
    render(<StepView {...props} />)
    await waitFor(() => screen.getByText('position 1 / 2'))
    fireEvent.click(screen.getByRole('button', { name: 'Play' }))
    await act(async () => { vi.advanceTimersByTime(1000) })
    expect(screen.getByText('position 2 / 2')).toBeInTheDocument()
    await act(async () => { vi.advanceTimersByTime(1000) })
    expect(screen.getByRole('button', { name: 'Play' })).toBeInTheDocument()
    vi.useRealTimers()
  })
  it('static algorithms have no playback controls but keep the number switch', async () => {
    vi.spyOn(api, 'steps').mockResolvedValue(mk('static'))
    render(<StepView {...props} algo={{ ...algo, step_mode: 'static' }} />)
    await waitFor(() => screen.getByText(/does not work by sliding/))
    expect(screen.queryByRole('button', { name: 'Play' })).toBeNull()
    expect(screen.getAllByRole('radio', { name: 'Numbers' })).toHaveLength(2)
  })
  it('shows a backend error instead of stale numbers', async () => {
    vi.spyOn(api, 'steps').mockRejectedValue(new Error('The region must lie inside the 10×10 output image.'))
    render(<StepView {...props} />)
    await waitFor(() => expect(screen.getByText(/must lie inside/)).toBeInTheDocument())
  })
})

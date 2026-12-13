import { fireEvent, render, screen } from '@testing-library/react'
import { GenericChanges } from '../src/components/generic/GenericChanges'
import { GenericInspector } from '../src/components/generic/GenericInspector'
import { GenericStages } from '../src/components/generic/GenericStages'
import { cellFormatter, showValue } from '../src/components/generic/formatCell'
import { buildGenericReport } from '../src/utils/report'
import { useGeneric } from '../src/stores/generic'
import { api } from '../src/services/api'
import type { AlgorithmMeta, GenericInspect, GenericResult } from '../src/types/api'

const result: GenericResult = {
  layout: 'generic', algorithm: 'otsu_thresholding', result_id: 'r'.repeat(32), image_id: 'i'.repeat(32), cache_hit: false, parameters: { blur: false },
  notices: ['This algorithm works on one channel, so the colour image was first converted to grayscale: Y = 0.299R + 0.587G + 0.114B.'],
  input_metadata: { width: 8, height: 8, channels: 3, dtype: 'uint8', channel_names: ['R', 'G', 'B'] },
  output_metadata: { width: 8, height: 8, channels: 1, dtype: 'uint8' },
  stages: [
    { id: 'hist', title: 'Histogram', kind: 'plot', explanation: 'Where the cut falls.', image: null, label: 'computed', numbers: { T_star: 117 }, size: null,
      data: { x: [0, 1, 2], series: [{ name: 'pixels', y: [1, 5, 2] }], kind: 'bar', xlabel: 'intensity', ylabel: 'count', vlines: [{ x: 1, label: 'T = 1' }] } },
    { id: 'kernel', title: 'Matrix', kind: 'matrix', explanation: 'A 2×2 matrix.', image: null, label: 'computed', numbers: null, size: null, data: { matrix: [[1, 2], [3, 4.5]], fmt: '.2f' } },
    { id: 'tbl', title: 'Table', kind: 'table', explanation: 'Rows.', image: null, label: 'computed', numbers: null, size: null, data: { columns: ['a', 'b'], rows: [[1, 'x']] } },
    { id: 'note', title: 'Idea', kind: 'conceptual', explanation: 'Just an idea.', image: null, label: 'illustration', numbers: null, size: null, data: null },
  ],
  mathematical_data: { equations: [{ title: 'Rule', tex: 'x' }], values: { T_star: 117 }, locality: 'Global.', simulated: '' },
  change_analysis: { stats_input: [], stats_output: [], stats_basis: 'per channel', histogram_input: [[1]], histogram_output: [[1]], same_size: true, channel_names_input: ['R'], channel_names_output: ['Gray'], difference: null },
  processing_time_ms: 3, images: { input: '/i.png', output: '/o.png' },
  input_record: { id: 'i'.repeat(32), width: 8, height: 8, channels: 3, dtype: 'uint8', source_format: 'PNG', source_mode: 'RGB', bit_depth_source: 8, size_bytes: 1, alpha_discarded: false, kind: 'upload', name: 'x.png' },
}

describe('formatting helpers', () => {
  it('formats cells by the backend hint', () => {
    expect(cellFormatter('d')(3.6)).toBe('4')
    expect(cellFormatter('.3f')(0.12345)).toBe('0.123')
    expect(cellFormatter('g')(0.5)).toBe('0.5')
    expect(cellFormatter(undefined)(1 / 3)).toBe('0.3333')
  })
  it('shows values honestly (null as dash, booleans as words, long JSON truncated)', () => {
    expect(showValue(null)).toBe('-'); expect(showValue(true)).toBe('yes'); expect(showValue(12)).toBe('12')
    expect(showValue(0.123456789)).toBe('0.123457')
    expect(showValue(Array.from({ length: 200 }, (_, i) => i)).endsWith('…')).toBe(true)
  })
})

describe('GenericStages', () => {
  it('renders each kind of stage and marks illustrations differently from computed stages', () => {
    let idx = 0
    const { rerender } = render(<GenericStages result={result} index={idx} onIndex={(i) => { idx = i }} />)
    expect(screen.getAllByRole('tab')).toHaveLength(4)
    expect(screen.getByText('computed')).toBeInTheDocument()
    expect(screen.getByText('T star:', { exact: false })).toBeInTheDocument()
    rerender(<GenericStages result={result} index={1} onIndex={() => {}} />)
    expect(screen.getByText('4.50')).toBeInTheDocument()
    rerender(<GenericStages result={result} index={2} onIndex={() => {}} />)
    expect(screen.getByRole('columnheader', { name: 'a' })).toBeInTheDocument()
    rerender(<GenericStages result={result} index={3} onIndex={() => {}} />)
    expect(screen.getByText('illustration')).toBeInTheDocument()
  })
  it('stage tabs call onIndex', () => {
    const onIndex = vi.fn()
    render(<GenericStages result={result} index={0} onIndex={onIndex} />)
    fireEvent.click(screen.getAllByRole('tab')[2])
    expect(onIndex).toHaveBeenCalledWith(2)
    expect(screen.getByLabelText('Previous stage')).toBeDisabled()
  })
})

describe('GenericChanges', () => {
  it('explains why no pairwise metrics are shown instead of inventing them', () => {
    render(<GenericChanges result={result} />)
    expect(screen.getByText(/Pairwise comparison metrics/)).toBeInTheDocument()
    expect(screen.queryByText(/SSIM vs original/)).not.toBeInTheDocument()
  })
})

describe('GenericInspector', () => {
  const ins: GenericInspect = {
    x: 3, y: 4, layout: 'generic', channel_names_input: ['Gray'], channel_names_output: ['Gray'], input_pixel: [10], output_pixel: [255], same_size: true,
    input_patch: [Array.from({ length: 7 }, () => Array(7).fill(10))], output_patch: [Array.from({ length: 7 }, () => Array(7).fill(255))],
    patch_inside: Array.from({ length: 7 }, () => Array(7).fill(true)), dependency: 'Per-pixel.', notices: [], lines: ['I = 10, T = 128 → 0'], tables: [], verified: true,
  }
  it('shows the verified tag only when the backend re-derived the value', () => {
    const { rerender } = render(<GenericInspector data={ins} />)
    expect(screen.getByText(/equals output/)).toBeInTheDocument()
    rerender(<GenericInspector data={{ ...ins, verified: null }} />)
    expect(screen.getByText(/not independently re-derived/)).toBeInTheDocument()
    rerender(<GenericInspector data={{ ...ins, verified: false }} />)
    expect(screen.getByText(/differs from output/)).toBeInTheDocument()
  })
  it('handles outputs that have no one-to-one pixel', () => {
    render(<GenericInspector data={{ ...ins, output_pixel: undefined, output_patch: undefined, same_size: false, note: 'Different size.' }} />)
    expect(screen.getByText('Different size.')).toBeInTheDocument()
  })
})

describe('report', () => {
  it('includes notices, equations, computed values, stages and the honest verification status', () => {
    const md = buildGenericReport(result, null, 'Otsu')
    expect(md).toContain('NOTICE'); expect(md).toContain('$$x$$'); expect(md).toContain('T_star: 117'); expect(md).toContain('[illustration]')
  })
})

describe('generic store', () => {
  const algo = { id: 'otsu_thresholding', name: 'Otsu', params: [{ id: 'blur', default: false }], supports_pixel_inspector: true } as unknown as AlgorithmMeta
  beforeEach(() => vi.restoreAllMocks())
  it('ignores a stale response when a newer request was made', async () => {
    const slow = { ...result, result_id: 'slow'.padEnd(32, '0') }, fast = { ...result, result_id: 'fast'.padEnd(32, '0') }
    let n = 0
    vi.spyOn(api, 'processGeneric').mockImplementation(() => new Promise((res) => { const me = ++n; setTimeout(() => res(me === 1 ? slow : fast), me === 1 ? 60 : 5) }))
    vi.spyOn(api, 'inspectGeneric').mockResolvedValue({} as GenericInspect)
    useGeneric.getState().init(algo)
    useGeneric.getState().setImage(result.input_record)
    useGeneric.getState().setParams({ blur: true }, true)
    await new Promise((r) => setTimeout(r, 120))
    expect(useGeneric.getState().result?.result_id).toBe(fast.result_id)
  })
  it('surfaces backend errors without crashing', async () => {
    vi.spyOn(api, 'processGeneric').mockRejectedValue(new Error('Median: size must be odd.'))
    useGeneric.getState().init(algo)
    useGeneric.getState().setImage(result.input_record)
    await new Promise((r) => setTimeout(r, 20))
    expect(useGeneric.getState().status).toBe('error')
    expect(useGeneric.getState().error).toBe('Median: size must be odd.')
  })
})

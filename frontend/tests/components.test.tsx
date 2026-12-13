import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { MatrixGrid } from '../src/components/mathematics/MatrixGrid'
import { ParameterPanel } from '../src/components/algorithm-workspace/ParameterPanel'
import { filterAlgorithms } from '../src/pages/Explore'
import Docs from '../src/pages/Docs'
import type { AlgorithmMeta, ParamDef } from '../src/types/api'

const defs: ParamDef[] = [
  { id: 'kernel_size', label: 'Kernel size', type: 'integer', default: 5, min: 3, max: 31, step: 2, odd_only: true, options: [], description: 'odd' },
  { id: 'sigma_x', label: 'Sigma X', type: 'number', default: 1, min: 0.1, max: 20, step: 0.1, odd_only: false, options: [], description: 'x' },
  { id: 'link_sigma', label: 'Link σy to σx', type: 'boolean', default: true, odd_only: false, options: [], description: 'link' },
  { id: 'sigma_y', label: 'Sigma Y', type: 'number', default: 1, min: 0.1, max: 20, step: 0.1, odd_only: false, options: [], description: 'y', disabled_when: 'link_sigma' },
  { id: 'border', label: 'Border', type: 'select', default: 'reflect101', odd_only: false, description: 'b', options: [{ value: 'reflect101', label: 'Reflect 101' }, { value: 'constant', label: 'Constant' }] },
]

describe('ParameterPanel', () => {
  it('renders one control per parameter definition and disables linked sigma-y', () => {
    render(<ParameterPanel defs={defs} params={{ kernel_size: 5, sigma_x: 2, link_sigma: true, sigma_y: 1, border: 'reflect101' }} onChange={() => {}} />)
    expect(screen.getByLabelText(/Kernel size/, { selector: 'input' })).toBeInTheDocument()
    expect(screen.getByLabelText(/Sigma Y/, { selector: 'input' })).toBeDisabled()
    // linked σy mirrors σx
    expect((screen.getByLabelText(/Sigma Y/, { selector: 'input' }) as HTMLInputElement).value).toBe('2')
  })
  it('keeps kernel size odd when an even number is typed', () => {
    const onChange = vi.fn()
    render(<ParameterPanel defs={defs} params={{ kernel_size: 5, sigma_x: 1, link_sigma: true, sigma_y: 1, border: 'reflect101' }} onChange={onChange} />)
    fireEvent.change(screen.getByLabelText(/Kernel size/, { selector: 'input' }), { target: { value: '8' } })
    expect(onChange).toHaveBeenCalledWith({ kernel_size: 9 })
  })
  it('unlinking sigma starts sigma-y at the current sigma-x and applies immediately', () => {
    const onChange = vi.fn()
    render(<ParameterPanel defs={defs} params={{ kernel_size: 5, sigma_x: 2.5, link_sigma: true, sigma_y: 1, border: 'reflect101' }} onChange={onChange} />)
    fireEvent.click(screen.getByRole('switch'))
    expect(onChange).toHaveBeenCalledWith({ link_sigma: false, sigma_y: 2.5 }, true)
  })
  it('select changes are applied immediately', () => {
    const onChange = vi.fn()
    render(<ParameterPanel defs={defs} params={{ kernel_size: 5, sigma_x: 1, link_sigma: true, sigma_y: 1, border: 'reflect101' }} onChange={onChange} />)
    fireEvent.change(screen.getByLabelText(/Border/, { selector: 'select' }), { target: { value: 'constant' } })
    expect(onChange).toHaveBeenCalledWith({ border: 'constant' }, true)
  })
})

describe('MatrixGrid', () => {
  it('shows values and marks border cells', () => {
    render(<MatrixGrid values={[[1, 2], [3, 4]]} format={String} mask={[[true, false], [false, false]]} title={(v) => `v${v}`} />)
    expect(screen.getByText('4')).toBeInTheDocument()
    expect(screen.getByTitle('v1').getAttribute('style')).toContain('repeating-linear-gradient')
    expect(screen.getByTitle('v2').getAttribute('style') ?? '').not.toContain('repeating-linear-gradient')
  })
  it('hides numbers in very wide grids (colour only) but keeps them in tooltips', () => {
    const big = Array.from({ length: 15 }, (_, r) => Array.from({ length: 15 }, (_, c) => r * 15 + c))
    render(<MatrixGrid values={big} format={String} title={(v) => `cell ${v}`} />)
    expect(screen.queryByText('224')).not.toBeInTheDocument()
    expect(screen.getByTitle('cell 224')).toBeInTheDocument()
  })
})

describe('library filtering', () => {
  const mk = (id: string, name: string, cat: string, status: 'implemented' | 'planned'): AlgorithmMeta => ({
    id, name, category_id: cat, status, difficulty: 'beginner', summary: `${name} summary`, math_concept: '', applications: [], input_types: [],
    visualizations: [], params: [], stages: [], metrics: [], supports_pixel_inspector: false, supports_region_animation: false, content: {} })
  const all = [mk('gaussian_blur', 'Gaussian Blur', 'spatial_filtering', 'implemented'), mk('sobel', 'Sobel X and Y', 'edge_detection', 'planned'), mk('mean', 'Mean Filter', 'spatial_filtering', 'planned')]
  it('searches by name, category and status', () => {
    expect(filterAlgorithms(all, 'blur', '', '').map((a) => a.id)).toEqual(['gaussian_blur'])
    expect(filterAlgorithms(all, '', 'spatial_filtering', '').length).toBe(2)
    expect(filterAlgorithms(all, '', '', 'implemented').map((a) => a.id)).toEqual(['gaussian_blur'])
    expect(filterAlgorithms(all, 'zzz', '', '')).toEqual([])
  })
})

describe('Docs page', () => {
  it('states the scientific-correctness rules', () => {
    render(<MemoryRouter><Docs /></MemoryRouter>)
    expect(screen.getByText(/only source of numbers/i)).toBeInTheDocument()
  })
})

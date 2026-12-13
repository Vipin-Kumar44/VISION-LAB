import { bytes, clamp, fixed, ms, weight } from '../src/utils/format'

describe('format helpers', () => {
  it('formats numbers with explicit precision', () => {
    expect(fixed(1.23456, 2)).toBe('1.23')
    expect(fixed(null)).toBe('-')
    expect(weight(0.1591558, 5)).toBe('0.15916')
    expect(weight(1e-9)).toMatch(/e-9/)
    expect(weight(0)).toBe('0')
  })
  it('formats sizes and durations', () => {
    expect(bytes(512)).toBe('512 B')
    expect(bytes(2048)).toBe('2.0 KB')
    expect(ms(3.456)).toBe('3.46 ms')
    expect(ms(2500)).toBe('2.50 s')
  })
  it('clamps', () => { expect(clamp(5, 0, 3)).toBe(3); expect(clamp(-1, 0, 3)).toBe(0) })
})

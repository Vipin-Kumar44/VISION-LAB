export type Difficulty = 'beginner' | 'intermediate' | 'advanced'

export interface ParamOption { value: string; label: string }
export interface ParamDef {
  id: string
  label: string
  type: 'integer' | 'number' | 'select' | 'boolean' | 'image'
  default: number | string | boolean
  description: string
  min?: number | null
  max?: number | null
  step?: number | null
  odd_only: boolean
  options: ParamOption[]
  disabled_when?: string | null
}
export interface StageDef { id: string; title: string; kind: 'image' | 'matrix' | 'on_demand' | 'conceptual'; blurb: string }
export interface Lesson { title: string; text: string; params: Params }
export interface AlgoContent {
  tagline?: string; what?: string; why?: string; how?: string[]; deep?: string[]
  terminology?: { term: string; definition: string }[]
  checks?: { q: string; a: string }[]
  lessons?: Lesson[]
  limitations?: string
  layout?: string; simulated?: string
}
export interface AlgorithmMeta {
  id: string; name: string; category_id: string; difficulty: Difficulty
  summary: string; math_concept: string; status: 'implemented' | 'planned'
  applications: string[]; input_types: string[]; visualizations: string[]
  params: ParamDef[]; stages: StageDef[]; metrics: string[]
  supports_pixel_inspector: boolean; supports_region_animation: boolean
  content: AlgoContent
  step_mode?: 'window' | 'pixel' | 'static'
}
export interface Category { id: string; letter: string; name: string; blurb: string; count: number; implemented: number }

export type Params = Record<string, number | string | boolean>

export interface ImageRecord {
  id: string; width: number; height: number; channels: number; dtype: string
  source_format: string; source_mode: string; bit_depth_source: number; size_bytes: number
  alpha_discarded: boolean; kind: 'upload' | 'sample'; name: string; url?: string
}

export interface ChannelStats { channel: string; mean: number; std: number; min: number; max: number }
export interface ChangeAnalysis {
  stats_input: ChannelStats[]; stats_output: ChannelStats[]; stats_basis: string
  histogram_input: number[][]; histogram_output: number[][]
  difference: {
    mean_abs_difference: number; max_abs_difference: number; rmse: number; mse: number
    psnr_db: number | null; ssim: number; ssim_window: number; changed_pixel_fraction: number
    difference_gain: number; reference: string; interpretation: string
  }
  sharpness: { edge_energy_input: number; edge_energy_output: number; edge_energy_ratio: number | null; definition: string }
}
export interface KernelData {
  size: number; radius: number; sigma_x: number; sigma_y: number; matrix: number[][]
  row_x: number[]; row_y: number[]; sum: number; raw_sum_before_normalisation: number
  center_weight: number; min_weight: number; max_weight: number
  continuous_mass_inside_window_approx: number; mass_note: string
}
export interface StageResult {
  id: string; title: string; kind: StageDef['kind']; image?: 'input' | 'padded' | 'output' | 'difference' | null
  explanation: string; numbers?: Record<string, number>
}
export interface ProcessResult {
  algorithm: string; result_id: string; image_id: string; cache_hit: boolean
  parameters: Params
  input_metadata: { width: number; height: number; channels: number; dtype: string; channel_names: string[] }
  output_metadata: { width: number; height: number; channels: number; dtype: string }
  kernel: KernelData
  mathematical_data: {
    equations: Record<string, string>
    values: Record<string, string | number>
    arithmetic: Record<string, string | number>
    locality: string
  }
  stages: StageResult[]
  change_analysis: ChangeAnalysis
  processing_time_ms: number
  images: { input: string; output: string; padded: string; difference: string }
  input_record: ImageRecord
}
export interface InspectChannel {
  channel: string; neighborhood: number[][]; products: number[][]; weighted_sum: number
  rounded: number; clipped: number; output_pixel: number; matches_output: boolean; input_pixel: number
}
export interface InspectResult {
  x: number; y: number; kernel_size: number; radius: number; border: string; kernel: number[][]
  channels: InspectChannel[]; is_padding: boolean[][]; source_coordinates: (number[] | null)[][]
  padding_cells: number; total_cells: number; touches_border: boolean
  border_explanation: string; all_match: boolean; dependency: string
}
export interface RegionResult {
  x0: number; y0: number; width: number; height: number; radius: number; kernel: number[][]
  channel_names: string[]; patch: number[][][]; patch_is_padding: boolean[][]
  input: number[][][]; weighted_sums: number[][][]; output: number[][][]
}

// ------------------------------------------------------------------ generic-engine results
export interface GenericStage {
  id: string; title: string; kind: 'image' | 'matrix' | 'table' | 'plot' | 'conceptual'
  explanation: string; image: string | null; label: 'computed' | 'illustration'
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  data: any
  numbers: Record<string, number> | null
  size: [number, number] | null
}
export interface GenericDifference {
  mean_abs_difference: number; max_abs_difference: number; rmse: number; psnr_db: number | null; ssim: number
  ssim_window: number; changed_pixel_fraction: number; difference_gain: number; basis: string; reference: string
}
export interface GenericChange {
  stats_input: ChannelStats[]; stats_output: ChannelStats[]; stats_basis: string
  histogram_input: number[][]; histogram_output: number[][]; same_size: boolean
  channel_names_input: string[]; channel_names_output: string[]; difference: GenericDifference | null
}
export interface GenericResult {
  layout: 'generic'; algorithm: string; result_id: string; image_id: string; cache_hit: boolean
  parameters: Params; notices: string[]
  input_metadata: { width: number; height: number; channels: number; dtype: string; channel_names: string[] }
  output_metadata: { width: number; height: number; channels: number; dtype: string }
  stages: GenericStage[]
  mathematical_data: { equations: { title: string; tex: string }[]; values: Record<string, unknown>; locality: string; simulated: string }
  change_analysis: GenericChange
  processing_time_ms: number
  images: Record<string, string>
  input_record: ImageRecord
}
export interface GenericInspectTable { title: string; matrix: number[][]; fmt?: string; colorize?: boolean }
export interface GenericInspect {
  x: number; y: number; layout: 'generic'; channel_names_input: string[]; channel_names_output?: string[]
  input_pixel: number[]; input_patch: number[][][]; patch_inside: boolean[][]
  output_pixel?: number[]; output_patch?: number[][][]; same_size: boolean; note?: string
  dependency: string; notices: string[]; lines: string[]; tables: GenericInspectTable[]; verified?: boolean | null
}

// ------------------------------------------------------------------------ pipelines
export interface PipelineStepResult {
  index: number; algorithm: string; name: string; parameters: Params
  input_image_id: string; output_image_id: string; output_url: string; result_id: string
  input_size: [number, number]; output_size: [number, number]; input_channels: number; output_channels: number
  notices: string[]; simulated: string; values: Record<string, string | number | boolean | null>
  mean_abs_change_vs_input: number | null; processing_time_ms: number | null
}
export interface PipelineResult {
  input: { image_id: string; url: string; width: number; height: number; name: string }
  steps: PipelineStepResult[]; total_time_ms: number
}

// ------------------------------------------------------------------ step-by-step ("watch it compute")
export interface StepEntry {
  x: number; y: number; wx: number; wy: number
  pixel_in: number[] | null; pixel_out: number[]
  lines: string[]; tables: GenericInspectTable[]; verified: boolean | null
}
export interface StepsResult {
  mode: 'window' | 'pixel' | 'static'; algorithm: string
  region: { x0: number; y0: number; width: number; height: number }
  channel_names_input: string[]; channel_names_output: string[]
  output: number[][][]; notices: string[]; same_size: boolean
  window: { kh: number; kw: number } | null
  steps: StepEntry[]; verified_all: boolean | null
  input: { x0: number; y0: number; values: number[][][]; outside: boolean[][]; known: boolean[][]; border: string | null }
}

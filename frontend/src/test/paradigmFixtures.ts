import { ParadigmConfig } from '../api'

export const p300Paradigm: ParadigmConfig = {
  paradigm_id: 'p300-oddball',
  name: 'P300 Oddball',
  description: 'Synthetic P300 test paradigm',
  events: {
    '1': 'standard',
    '2': 'target',
    '10': 'correct_response',
    '11': 'incorrect_response',
    boundary: 'boundary',
  },
  conditions: {
    standard: { label: '标准刺激', event_codes: ['1'], role: 'reference' },
    target: { label: '目标刺激', event_codes: ['2'], role: 'target' },
  },
  responses: { correct: ['10'], incorrect: ['11'], boundary: ['boundary'] },
  recording: { crop_after_balanced_block: false, block_boundary_events: [] },
  erp: {
    epoch_window_seconds: [-0.2, 0.8],
    baseline_window_seconds: [-0.2, 0],
    reference_condition: 'standard',
    components: {
      P300: { time_window_seconds: [0.3, 0.6], roi_channels: ['Pz', 'Cz'] },
    },
    aggregates: {},
    plot_channels: ['Fz', 'Cz', 'Pz'],
    difference_channel: 'Pz',
    topography_times_seconds: [0.3, 0.4, 0.5],
  },
  tfr: {
    conditions: ['standard', 'target'],
    channels: ['Fz', 'Cz', 'Pz'],
    frequency_hz: [3, 30],
    epoch_window_seconds: [-0.8, 1.2],
    baseline_window_seconds: [-0.5, -0.1],
    bands: { theta: { frequency_hz: [4, 7] } },
  },
}

export const sub03Paradigm: ParadigmConfig = {
  ...p300Paradigm,
  paradigm_id: 'sub03-ui',
  name: 'UI 错误类型实验',
  conditions: {
    correct_ui: { label: '正确界面', event_codes: ['21'], role: 'reference' },
    semantic_error: { label: '语义错误', event_codes: ['22'], role: 'comparison' },
    attribute_error: { label: '属性错误', event_codes: ['23'], role: 'comparison' },
    structural_error: { label: '结构错误', event_codes: ['24'], role: 'comparison' },
    information_missing: { label: '信息缺失', event_codes: ['25'], role: 'comparison' },
  },
  erp: {
    ...p300Paradigm.erp,
    reference_condition: 'correct_ui',
    aggregates: {
      all_errors: [
        'semantic_error',
        'attribute_error',
        'structural_error',
        'information_missing',
      ],
    },
  },
}

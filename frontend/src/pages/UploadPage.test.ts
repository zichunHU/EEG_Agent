import { describe, expect, it } from 'vitest'
import { defaultRunPermissionMode } from '../api'
import { defaultAnalysisIntent } from './UploadPage'

describe('upload analysis intent', () => {
  it('uses autonomous Tool execution while retaining scientific Review gates', () => {
    expect(defaultRunPermissionMode).toBe('auto')
  })

  it('prefills the review-gated data-driven EEG workflow', () => {
    const intent = defaultAnalysisIntent(
      'new_oddball.vhdr',
      'vhdr',
      'p300-oddball',
      'P300 Oddball',
    )
    expect(intent).toContain('new_oddball.vhdr')
    expect(intent).toContain('P300 Oddball')
    expect(intent).toContain('paradigm configuration')
    expect(intent).toContain('recommend_analysis_config')
    expect(intent).toContain('不得从编号或文件名猜测')
    expect(intent).toContain('四个科学门禁必须等待用户决定')
    expect(intent).toContain('recording DatasetVersion 创建后')
    expect(intent).toContain('parent_version_id=null')
    expect(intent.indexOf('apply_recording_plan')).toBeLessThan(
      intent.indexOf('recommend_analysis_config'),
    )
    expect(intent).toContain('report_bindings.json')
    expect(intent).toContain('new_oddball_analysis_report.md')
    expect(intent).not.toContain('Clean Rawdata')
  })

  it('starts CNT files with the same review-gated Agent workflow', () => {
    const intent = defaultAnalysisIntent(
      'Acquisition 02 Data.cnt',
      'cnt',
      'p300-oddball',
      'P300 Oddball',
    )

    expect(intent).toContain('inspect_eeg_bundle')
    expect(intent).toContain('recommend_analysis_config')
    expect(intent).toContain('P300 Oddball')
    expect(intent).not.toContain('does not support .cnt')
  })
})

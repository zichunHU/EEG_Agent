import { describe, expect, it } from 'vitest'
import { defaultAnalysisIntent } from './UploadPage'

describe('upload analysis intent', () => {
  it('prefills the review-gated data-driven EEG workflow', () => {
    const intent = defaultAnalysisIntent('sub03.vhdr', 'vhdr')
    expect(intent).toContain('sub03.vhdr')
    expect(intent).toContain('recommend_analysis_config')
    expect(intent).toContain('逐项建议、依据、置信度与备选项')
    expect(intent).toContain('不得从未知事件编号猜测')
    expect(intent).toContain('四个科学门禁必须暂停')
    expect(intent).toContain('report_bindings.json')
    expect(intent).toContain('sub03_analysis_report.md')
    expect(intent).not.toContain('Clean Rawdata')
  })
})

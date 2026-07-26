import { describe, expect, it } from 'vitest'
import { defaultAnalysisIntent } from './UploadPage'

describe('upload analysis intent', () => {
  it('prefills the safe audited sub03 ERP workflow', () => {
    const intent = defaultAnalysisIntent('sub03.vhdr', 'vhdr')
    expect(intent).toContain('sub03.vhdr')
    expect(intent).toContain('选择出现次数最多的真实事件类型')
    expect(intent).toContain('优先 Pz 通道')
    expect(intent).toContain('描述性 ERP 主峰')
    expect(intent).toContain('不得称为 P300')
    expect(intent).toContain('sub03_analysis_report.md')
    expect(intent).not.toContain('Clean Rawdata')
  })
})

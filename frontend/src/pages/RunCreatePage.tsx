import { AlertCircle, FileText, Play, ShieldCheck, Upload } from 'lucide-react'
import { ChangeEvent, DragEvent, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { continueRun, createRun, uploadFiles } from '../api'
import PageHeader from '../components/PageHeader'

const defaultGoal = `请使用分阶段 EEG 工作台分析上传的 BrainVision 或 EEGLAB 数据集。

先调用 inspect_eeg_bundle 检查每个主数据包，再根据实验说明与实际 PSD、采样率、通道、
坐标、参考和事件分布调用 recommend_analysis_config。不得从未知事件编号猜测条件语义。

recording、连续预处理、ICA 和 epoch 四个阶段必须逐次暂停等待科学审阅；未经批准不得
裁剪、插值、ASR、剔除 IC 或坏 epoch。批准后执行行为、ERP、拓扑、ERSP/ITC 与单被试探索
统计，最后生成 Markdown、SET/FDT、JSON/CSV、PNG、bindings 和 SHA-256 manifest。`

const eegRunExtensions = ['set', 'fdt', 'vhdr', 'vmrk', 'eeg', 'cnt', 'edf', 'mat']
const evidenceExtensions = ['csv', 'tsv', 'xlsx', 'json', 'md', 'txt', 'png', 'jpg', 'jpeg']

export default function RunCreatePage() {
  const navigate = useNavigate()
  const fileRef = useRef<HTMLInputElement>(null)
  const [goal, setGoal] = useState(defaultGoal)
  const [audience, setAudience] = useState('课程实验报告')
  const [files, setFiles] = useState<File[]>([])
  const [autoApprove, setAutoApprove] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const chooseFiles = (event: ChangeEvent<HTMLInputElement>) => {
    setFiles(Array.from(event.target.files ?? []))
  }

  const dropFiles = (event: DragEvent) => {
    event.preventDefault()
    setFiles(Array.from(event.dataTransfer.files))
  }

  const submit = async () => {
    if (!goal.trim()) {
      setError('请输入分析目标')
      return
    }
    setBusy(true)
    setError('')
    try {
      const detail = await createRun({
        goal: goal.trim(),
        audience,
        permission_mode: autoApprove ? 'auto' : 'manual',
      })
      if (files.length) await uploadFiles(detail.run.run_id, files)
      await continueRun(detail.run.run_id)
      navigate(`/runs/${detail.run.run_id}`)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : '创建 Run 失败')
    } finally {
      setBusy(false)
    }
  }

  return <div>
    <PageHeader
      eyebrow="Agent Run"
      title="创建 EEG 分析 Run"
      description="上传实验材料后，Agent 会按项目 Skill 与受控工具执行，并把结构化检查结果和 Markdown 报告保存为可下载产物。"
    />
    <div className="run-create-grid">
      <section className="card run-card">
        <div className="card-header">
          <div><span className="eyebrow">Run Setup</span><h2>Run 信息</h2></div>
        </div>
        <label className="run-field">分析目标
          <textarea value={goal} onChange={event => setGoal(event.target.value)} rows={10} />
        </label>
        <label className="run-field">报告受众
          <select value={audience} onChange={event => setAudience(event.target.value)}>
            <option>课程实验报告</option>
            <option>研究笔记</option>
            <option>学术论文</option>
          </select>
        </label>
        <label className="run-toggle">
          <input type="checkbox" checked={autoApprove} onChange={event => setAutoApprove(event.target.checked)} />
          <span><ShieldCheck size={17} /><strong>本 Run 自动授权检查与报告写入</strong><small>用于从上传到产物生成连续跑通；仍只会执行项目白名单工具。</small></span>
        </label>
        <div className="run-field">实验材料
          <div className="run-dropzone" onDrop={dropFiles} onDragOver={event => event.preventDefault()} onClick={() => fileRef.current?.click()}>
            <Upload size={30} />
            <p>点击或拖入 SET/FDT、VHDR/VMRK/EEG、CNT/EDF/MAT、统计表或文本</p>
            {files.length > 0 && <strong>{files.map(file => file.name).join('、')}</strong>}
          </div>
          <input
            hidden
            multiple
            ref={fileRef}
            type="file"
            onChange={chooseFiles}
            accept={[...eegRunExtensions, ...evidenceExtensions].map(item => `.${item}`).join(',')}
          />
        </div>
        {error && <div className="inline-alert error"><AlertCircle size={16} />{error}</div>}
        <button className="button primary-button" disabled={busy || !goal.trim()} onClick={submit}>
          <Play size={16} />{busy ? '创建并启动中...' : '创建并启动'}
        </button>
      </section>

      <aside className="card run-card">
        <div className="card-header compact">
          <div><span className="eyebrow">Expected Flow</span><h2>本周验收链路</h2></div>
        </div>
        <div className="run-flow-list">
          <div><FileText size={18} /><span><strong>上传数据</strong><small>BrainVision 选择 `.vhdr`、`.vmrk`、`.eeg` 三件套，主入口是 `.vhdr`。</small></span></div>
          <div><ShieldCheck size={18} /><span><strong>四阶段门禁</strong><small>录制、连续预处理、ICA 与 epoch 均需独立科学审阅。</small></span></div>
          <div><FileText size={18} /><span><strong>完整数据包</strong><small>生成派生 SET/FDT、数值结果、QC 图、Markdown、bindings 与 manifest。</small></span></div>
        </div>
      </aside>
    </div>
  </div>
}

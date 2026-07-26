import {
  AlertCircle,
  CheckCircle2,
  FileUp,
  RotateCw,
  UploadCloud,
  X,
} from 'lucide-react'
import { ChangeEvent, DragEvent, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { continueRun, createRun, EegInfo, getEegInfo, uploadFiles } from '../api'
import PageHeader from '../components/PageHeader'
import { setCurrentRun } from '../currentRun'

type UploadStage =
  | 'idle'
  | 'creating'
  | 'uploading'
  | 'parsing'
  | 'starting'
  | 'navigating'
  | 'error'

const mainExtensions = ['cnt', 'edf', 'set', 'mat', 'vhdr'] as const
const companionExtensions = ['fdt', 'vmrk', 'eeg'] as const
const agentExtensions = new Set(['set', 'vhdr'])

function extensionOf(file: File) {
  return file.name.split('.').pop()?.toLowerCase() ?? ''
}

function isBusy(stage: UploadStage) {
  return ['creating', 'uploading', 'parsing', 'starting', 'navigating'].includes(stage)
}

function basename(path: string) {
  return path.trim().replace(/^["']|["']$/g, '').split(/[\\/]/).pop() ?? path
}

function referencedFile(header: string, key: 'DataFile' | 'MarkerFile') {
  const match = header.match(new RegExp(`^\\s*${key}\\s*=\\s*(.+?)\\s*$`, 'im'))
  return match ? basename(match[1]) : null
}

async function validateSelection(files: File[]) {
  const mainFiles = files.filter(file => mainExtensions.includes(extensionOf(file) as typeof mainExtensions[number]))
  if (mainFiles.length === 0) {
    throw new Error('请选择 .cnt、.edf、.set、.mat 或 BrainVision .vhdr 主文件。')
  }
  if (mainFiles.length > 1) {
    throw new Error('每个 Run 只能选择一个 EEG 主文件；请分别创建 Run。')
  }
  const unsupported = files.find(file =>
    ![...mainExtensions, ...companionExtensions].includes(
      extensionOf(file) as (typeof mainExtensions)[number] | (typeof companionExtensions)[number],
    ),
  )
  if (unsupported) {
    throw new Error(`不支持文件“${unsupported.name}”；只能上传 EEG 主文件及其 .fdt/.vmrk/.eeg 配套文件。`)
  }

  const main = mainFiles[0]
  const extension = extensionOf(main)
  const companionFiles = files.filter(file => file !== main)

  if (extension === 'vhdr') {
    const header = await main.text()
    const eegName = referencedFile(header, 'DataFile')
    const markerName = referencedFile(header, 'MarkerFile')
    if (!eegName || !markerName) {
      throw new Error('该 .vhdr 未声明 DataFile 或 MarkerFile，无法确认 BrainVision 三件套。')
    }
    const selectedNames = new Map(files.map(file => [file.name.toLowerCase(), file.name]))
    const missing = [eegName, markerName].filter(name => !selectedNames.has(name.toLowerCase()))
    if (missing.length > 0) {
      throw new Error(
        `BrainVision 必须同批上传 .vhdr 引用的原文件：${missing.join('、')}。请保持文件名不变。`,
      )
    }
    const unrelated = companionFiles.find(file =>
      ![eegName.toLowerCase(), markerName.toLowerCase()].includes(file.name.toLowerCase()),
    )
    if (unrelated) {
      throw new Error(`“${unrelated.name}”不是 ${main.name} 引用的配套文件，请重新选择。`)
    }
  } else if (extension === 'set') {
    const invalidCompanion = companionFiles.find(file => extensionOf(file) !== 'fdt')
    if (invalidCompanion) {
      throw new Error('EEGLAB .set 只能与其外置 .fdt 数据文件同批上传。')
    }
  } else if (companionFiles.length > 0) {
    throw new Error(`.${extension} 是单文件数据集，请不要附带 .fdt/.vmrk/.eeg 文件。`)
  }

  return main
}

function safeReportName(fileName: string) {
  const stem = fileName.replace(/\.[^.]+$/, '').replace(/[^a-zA-Z0-9_-]+/g, '_')
  return `${stem || 'eeg'}_analysis_report.md`
}

export function defaultAnalysisIntent(fileName: string, extension: string) {
  if (agentExtensions.has(extension)) {
    return `请对上传的 BrainVision 数据集“${fileName}”执行一次可审计的标准 EEG 分析。先激活 eeglab-dataset-inspection 并调用 inspect_eeg_dataset，以只读方式检查格式、采样率、EEG 与辅助通道、数据点、时长、事件、参考方式和导入警告；不得修改源文件，不执行滤波、重参考、ICA 或伪迹剔除。若检查确认存在真实事件标记，激活 erp-analysis 并调用 analyze_erp；未提供事件语义时使用工具的确定性安全默认值：选择出现次数最多的真实事件类型、优先 Pz 通道、Epoch -0.2–0.8 秒、基线 -0.2–0 秒、峰值窗 0.25–0.5 秒，并将结果标记为“描述性 ERP 主峰”，不得称为 P300，不进行显著性、脑区或临床解释。最后激活 markdown-report-authoring，生成 \`${safeReportName(fileName)}\`，仅引用真实 Tool 输出和 Artifact；任何步骤未执行或失败时必须明确说明，不得生成示例或虚构结果。`
  }
  return [
    `Load the uploaded EEG dataset "${fileName}" for real raw-waveform browsing.`,
    `The audited MATLAB/EEGLAB inspection tool does not support .${extension}; do not invoke it or fabricate an analysis conclusion.`,
    'Keep only real channels, sampling rate, duration, and raw signal data.',
  ].join(' ')
}

const stageText: Record<UploadStage, string> = {
  idle: '等待上传',
  creating: '正在创建分析任务',
  uploading: '正在上传文件',
  parsing: '正在读取 EEG',
  starting: '正在启动后台分析',
  navigating: '正在打开分析工作台',
  error: '处理失败',
}

export default function UploadPage() {
  const navigate = useNavigate()
  const inputRef = useRef<HTMLInputElement>(null)
  const [files, setFiles] = useState<File[]>([])
  const [mainFile, setMainFile] = useState<File | null>(null)
  const [info, setInfo] = useState<EegInfo | null>(null)
  const [stage, setStage] = useState<UploadStage>('idle')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [dragging, setDragging] = useState(false)
  const [analysisIntent, setAnalysisIntent] = useState('')

  const choose = async (nextFiles: File[]) => {
    if (nextFiles.length === 0 || isBusy(stage)) return
    setError('')
    setNotice('')
    setInfo(null)
    try {
      const nextMain = await validateSelection(nextFiles)
      setFiles(nextFiles)
      setMainFile(nextMain)
      setAnalysisIntent(defaultAnalysisIntent(nextMain.name, extensionOf(nextMain)))
      setStage('idle')
      if (extensionOf(nextMain) === 'set' && !nextFiles.some(file => extensionOf(file) === 'fdt')) {
        setNotice('如果该 .set 使用外置数据，请取消当前选择，并将对应 .fdt 与 .set 同批选择；内嵌数据的 .set 可直接继续。')
      } else if (!agentExtensions.has(extensionOf(nextMain))) {
        setNotice(`.${extensionOf(nextMain)} 当前仅支持真实原始波形浏览，不进入 MATLAB/EEGLAB Agent 检查流程。`)
      }
    } catch (reason) {
      setFiles([])
      setMainFile(null)
      setAnalysisIntent('')
      setStage('error')
      setError(reason instanceof Error ? reason.message : '文件选择无效。')
    }
  }

  const clearSelection = () => {
    if (isBusy(stage)) return
    setFiles([])
    setMainFile(null)
    setInfo(null)
    setAnalysisIntent('')
    setError('')
    setNotice('')
    setStage('idle')
    if (inputRef.current) inputRef.current.value = ''
  }

  const start = async () => {
    if (!mainFile || files.length === 0 || !analysisIntent.trim() || isBusy(stage)) return
    const extension = extensionOf(mainFile)
    setError('')

    try {
      setStage('creating')
      const detail = await createRun({
        goal: analysisIntent.trim(),
        audience: 'EEG Dashboard',
        permission_mode: 'auto',
      })

      setStage('uploading')
      const uploaded = await uploadFiles(detail.run.run_id, files)
      const mainUpload = uploaded.files.find(item => item.original_name === mainFile.name)
      if (!mainUpload) throw new Error('后端没有返回 EEG 主文件的上传记录。')

      setStage('parsing')
      let parsed: EegInfo | null = null
      try {
        parsed = await getEegInfo(detail.run.run_id, mainUpload.file_id)
        setInfo(parsed)
        setCurrentRun(detail.run.run_id, {
          runId: detail.run.run_id,
          fileId: mainUpload.file_id,
          name: mainFile.name,
          size: mainFile.size,
          format: extension,
          info: parsed,
        })
      } catch (reason) {
        if (!agentExtensions.has(extension)) throw reason
        setNotice(
          `原始波形接口暂未能解析该 .${extension}，但文件已完整上传；MATLAB/EEGLAB Agent 将在授权后进行只读检查。`,
        )
      }

      if (agentExtensions.has(extension)) {
        setStage('starting')
        await continueRun(detail.run.run_id)
      }

      setStage('navigating')
      setCurrentRun(detail.run.run_id)
      navigate(`/analysis?run_id=${encodeURIComponent(detail.run.run_id)}&file_id=${encodeURIComponent(mainUpload.file_id)}`)
    } catch (reason) {
      setStage('error')
      setError(reason instanceof Error ? reason.message : '创建、上传或启动 Run 失败。')
    }
  }

  const onFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const selected = Array.from(event.target.files ?? [])
    event.target.value = ''
    if (selected.length > 0) void choose(selected)
  }

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setDragging(false)
    if (!isBusy(stage)) void choose(Array.from(event.dataTransfer.files))
  }

  const busy = isBusy(stage)
  const extension = mainFile ? extensionOf(mainFile) : ''
  const agentEnabled = agentExtensions.has(extension)

  return <div>
    <PageHeader
      eyebrow="Dataset Intake"
      title="数据上传"
      description="导入 EEG 原始数据后自动开始分析。原始文件保持只读，后台会完成受控授权、执行与产物生成。"
    />
    <div className="upload-page-grid">
      <section className="card upload-card" data-od-id="upload-panel">
        <div className="card-header">
          <div>
            <span className="eyebrow">EEG Dataset</span>
            <h2>上传原始数据</h2>
            <p>支持 .cnt、.edf、.set、.mat、.vhdr；BrainVision 三件套必须保持原文件名并同批上传。</p>
          </div>
          <span className={`status-pill ${stage === 'error' ? 'neutral' : ''}`}>
            {busy ? <RotateCw className="spin" size={13} /> : <span className="status-dot" />}
            {stageText[stage]}
          </span>
        </div>

        <div
          className={`upload-dropzone ${dragging ? 'dragging' : ''}`}
          onClick={() => { if (!busy) inputRef.current?.click() }}
          onDragOver={event => event.preventDefault()}
          onDragEnter={() => { if (!busy) setDragging(true) }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          data-od-id="upload-dropzone"
        >
          <span className="large-icon-tile"><FileUp size={24} /></span>
          <h3>{mainFile ? mainFile.name : '拖入 EEG 文件，或点击选择'}</h3>
          <p>
            {files.length > 1
              ? `已选择 ${files.length} 个文件：${files.map(file => file.name).join('、')}`
              : 'SET 可同时选择 .fdt；BrainVision 请同时选择 .vhdr、.vmrk、.eeg'}
          </p>
          <button className="button primary-button" disabled={busy} type="button">
            <UploadCloud size={16} />选择 EEG 文件
          </button>
        </div>
        <input
          ref={inputRef}
          hidden
          multiple
          type="file"
          accept=".cnt,.edf,.set,.mat,.fdt,.vhdr,.vmrk,.eeg"
          onChange={onFileChange}
        />

        {mainFile && !busy && <button className="button" type="button" onClick={clearSelection}>
          <X size={15} />取消文件选择
        </button>}
        <label className="analysis-intent-field">
          <span>分析意图</span>
          <textarea
            className="form-input"
            rows={8}
            maxLength={10_000}
            value={analysisIntent}
            onChange={event => setAnalysisIntent(event.target.value)}
            placeholder="选择 EEG 文件后会预填一份安全、可编辑的分析提示词。"
            disabled={busy}
          />
          <small>{analysisIntent.length} / 10000 · 可在启动前编辑</small>
        </label>
        {notice && <div className="inline-alert"><AlertCircle size={16} />{notice}</div>}
        {error && <div className="inline-alert error"><AlertCircle size={16} />{error}</div>}
      </section>

      <aside className="card dataset-card" data-od-id="dataset-information">
        <div className="card-header compact">
          <div><span className="eyebrow">Metadata</span><h2>数据集信息</h2></div>
        </div>
        <dl className="metadata-grid">
          {[
            ['文件名称', mainFile?.name ?? '—'],
            ['文件大小', mainFile ? `${(mainFile.size / 1024 / 1024).toFixed(2)} MB` : '—'],
            ['通道数量', info ? `${info.channel_count} channels` : '上传后读取'],
            ['采样率', info ? `${Number(info.sampling_rate.toFixed(3))} Hz` : '上传后读取'],
            ['记录时长', info ? `${info.duration.toFixed(2)} s` : '上传后读取'],
            ['处理模式', mainFile ? (agentEnabled ? 'MATLAB/EEGLAB Agent' : '仅 Raw 波形') : '—'],
          ].map(([label, value]) => <div key={label}><dt>{label}</dt><dd className="mono">{value}</dd></div>)}
        </dl>
        <button
          className="button dark-button full-button"
          disabled={!mainFile || !analysisIntent.trim() || busy}
          onClick={() => void start()}
        >
          {busy ? <RotateCw className="spin" size={16} /> : <UploadCloud size={16} />}
          {agentEnabled ? '开始分析' : '导入并查看波形'}
        </button>
      </aside>
    </div>

    <section className="section-block card guidance-card" data-od-id="upload-guidance">
      <div><CheckCircle2 size={20} /><span><strong>自动授权与后台执行</strong><small>本次分析会自动批准所需的安全受控操作；授权记录保存在后台审计日志中，无需进入 Run 页面操作。</small></span></div>
      <div><CheckCircle2 size={20} /><span><strong>真实数据与能力边界</strong><small>SET/VHDR 可进入检查 Agent；CNT/EDF/MAT 当前只提供真实 Raw 波形浏览。</small></span></div>
      <div><RotateCw size={20} /><span><strong>完整审计记录</strong><small>每次分析的执行记录与文件版本均保存在后台，可用于结果追溯。</small></span></div>
    </section>
  </div>
}

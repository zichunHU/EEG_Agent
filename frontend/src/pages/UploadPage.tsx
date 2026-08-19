import {
  AlertCircle,
  CheckCircle2,
  FileUp,
  RotateCw,
  UploadCloud,
  X,
} from 'lucide-react'
import { ChangeEvent, DragEvent, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  continueRun,
  createRun,
  defaultRunPermissionMode,
  EegInfo,
  getEegInfo,
  listParadigms,
  ParadigmConfig,
  uploadFiles,
} from '../api'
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
const agentExtensions = new Set(['set', 'vhdr', 'cnt'])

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

export function defaultAnalysisIntent(
  fileName: string,
  extension: string,
  paradigmId = 'p300-oddball',
  paradigmName = paradigmId,
) {
  if (agentExtensions.has(extension)) {
    return `请对上传的数据集“${fileName}”执行可审计的分阶段 EEG 分析。当前选择的范式是“${paradigmName}”（${paradigmId}），所有事件、条件、反应、ERP 时间窗/ROI 与 TFR 参数必须来自当前 Run 的 paradigm configuration，不得从编号或文件名猜测。先调用 inspect_eeg_bundle 只读检查上传数据；随后创建并审批 apply_recording_plan，应用后取得 recording DatasetVersion。只有在 recording DatasetVersion 创建后，才可对该版本的精确 SET Artifact 再次执行 inspect_eeg_bundle，并以该 recording version_id 作为 parent_version_id 调用 recommend_analysis_config；不得对原始上传路径创建 parent_version_id=null 的 continuous Review。Continuous Review 获批后再执行连续预处理，随后依次执行 ICA、ICA Review、Epoch Review、ERP/TFR 和报告。数据事件与范式不匹配时必须暂停并向用户说明，而不是套用其他实验。recording、连续预处理、ICA 和 epoch 四个科学门禁必须等待用户决定；未经批准不得裁剪、插值、应用 ASR、删除 IC 或坏 epoch。最终生成 \`${safeReportName(fileName)}\`、派生 SET/FDT、JSON/CSV、PNG、report_bindings.json 与 manifest.json。`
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
  const [paradigms, setParadigms] = useState<ParadigmConfig[]>([])
  const [paradigmId, setParadigmId] = useState('')

  useEffect(() => {
    let cancelled = false
    void listParadigms()
      .then(items => {
        if (cancelled) return
        setParadigms(items)
      })
      .catch(reason => {
        if (!cancelled) setError(reason instanceof Error ? reason.message : '无法读取 EEG 范式配置')
      })
    return () => { cancelled = true }
  }, [])

  const choose = async (nextFiles: File[]) => {
    if (nextFiles.length === 0 || isBusy(stage)) return
    setError('')
    setNotice('')
    setInfo(null)
    try {
      const nextMain = await validateSelection(nextFiles)
      setFiles(nextFiles)
      setMainFile(nextMain)
      const paradigm = paradigms.find(item => item.paradigm_id === paradigmId)
      setAnalysisIntent(defaultAnalysisIntent(
        nextMain.name,
        extensionOf(nextMain),
        paradigmId,
        paradigm?.name ?? paradigmId,
      ))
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
    if (!mainFile || files.length === 0 || !paradigmId || !analysisIntent.trim() || isBusy(stage)) return
    const extension = extensionOf(mainFile)
    setError('')

    try {
      setStage('creating')
      const detail = await createRun({
        goal: analysisIntent.trim(),
        audience: 'EEG Dashboard',
        constraints: { paradigm_id: paradigmId },
        permission_mode: defaultRunPermissionMode,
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
          `原始波形接口暂未能解析该 .${extension}，但文件已完整上传；MATLAB/EEGLAB Agent 将自动进行只读检查。`,
        )
      }

      if (agentExtensions.has(extension)) {
        setStage('starting')
        await continueRun(detail.run.run_id)
      }

      setStage('navigating')
      setCurrentRun(detail.run.run_id)
      navigate(`/runs/${encodeURIComponent(detail.run.run_id)}`)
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
          <span>EEG 实验范式</span>
          <select
            className="form-input"
            value={paradigmId}
            disabled={busy}
            onChange={event => {
              const nextId = event.target.value
              setParadigmId(nextId)
              if (mainFile) {
                const paradigm = paradigms.find(item => item.paradigm_id === nextId)
                setAnalysisIntent(defaultAnalysisIntent(
                  mainFile.name,
                  extensionOf(mainFile),
                  nextId,
                  paradigm?.name ?? nextId,
                ))
              }
            }}
          >
            <option value="">请选择 EEG 实验范式</option>
            {paradigms.map(paradigm => <option key={paradigm.paradigm_id} value={paradigm.paradigm_id}>
              {paradigm.name}
            </option>)}
          </select>
          <small>{paradigms.find(item => item.paradigm_id === paradigmId)?.description ?? '正在读取后端范式配置…'}</small>
        </label>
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
          disabled={!mainFile || !paradigmId || !analysisIntent.trim() || busy}
          onClick={() => void start()}
        >
          {busy ? <RotateCw className="spin" size={16} /> : <UploadCloud size={16} />}
          {agentEnabled ? '开始分析' : '导入并查看波形'}
        </button>
      </aside>
    </div>

    <section className="section-block card guidance-card" data-od-id="upload-guidance">
      <div><CheckCircle2 size={20} /><span><strong>人工审核与受控执行</strong><small>需要科学审核、研究参数或工具权限时，Run 工作台会显示原因、方案和操作按钮；提交后 Agent 自动继续。</small></span></div>
      <div><CheckCircle2 size={20} /><span><strong>真实数据与能力边界</strong><small>SET/VHDR/CNT 可进入检查 Agent；EDF/MAT 当前只提供真实 Raw 波形浏览。</small></span></div>
      <div><RotateCw size={20} /><span><strong>完整审计记录</strong><small>每次分析的执行记录与文件版本均保存在后台，可用于结果追溯。</small></span></div>
    </section>
  </div>
}

import {
  Activity, AlertCircle, CheckCircle2, ChevronLeft, ChevronRight, Download,
  FileJson, FileText, Image as ImageIcon, Minus, Plus, RefreshCw, RotateCw,
  UploadCloud,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { Link, useSearchParams } from 'react-router-dom'
import remarkGfm from 'remark-gfm'
import {
  Artifact, artifactDownloadUrl, EegDatasetContext, EegInfo, EegRawWindow,
  getEegDataset, getEegRaw, getRun, listRuns, readArtifactText, runEventsUrl, RunDetail,
} from '../api'
import PageHeader from '../components/PageHeader'
import RunTracePanel from '../components/RunTracePanel'
import WaveformChart from '../components/WaveformChart'
import {
  clearCurrentRun, readCurrentDataset, readCurrentRunId, setCurrentRun,
} from '../currentRun'

type Tab = 'processing' | 'signal' | 'erp'

const tabs: Array<{ id: Tab; label: string; helper: string }> = [
  { id: 'processing', label: '分析结果', helper: '数据概况与真实分析产物' },
  { id: 'signal', label: '原始信号', helper: '通道、时间窗与真实波形' },
  { id: 'erp', label: '事件与 ERP', helper: '事件统计与实际 ERP 结果' },
]

interface InspectionSummary {
  sampling_rate?: number
  channel_count?: number
  event_count?: number
  event_types?: string[]
  trial_count?: number
  duration_seconds?: number
  file_format?: string
  point_count?: number
}

interface LegacyErpResult {
  event_type: string
  detected_events: number
  accepted_epochs: number
  rejected_epochs: number
  component: string
  channel: string
  latency: number
  amplitude: number
  confidence: string
  epoch_window_ms?: number[]
  baseline_window_ms?: number[]
}

interface WorkbenchErpComponent {
  component: string
  condition: string
  reference: string
  n_condition: number
  n_reference: number
  mean_difference_uv: number
  cohens_d: number
  bootstrap_ci95_uv: number[]
  permutation_p_exploratory: number
  permutation_p_holm: number
}

interface WorkbenchErpResult {
  conditions: Record<string, number>
  components: WorkbenchErpComponent[]
  bootstrap_iterations: number
  permutation_iterations: number
  random_seed: number
  inference_scope: string
}

type ErpResult = LegacyErpResult | WorkbenchErpResult

function isWorkbenchErpResult(result: ErpResult): result is WorkbenchErpResult {
  return 'conditions' in result && 'components' in result
}

function formatNumber(value: number | undefined, digits: number, suffix = '') {
  return Number.isFinite(value) ? `${value!.toFixed(digits)}${suffix}` : '—'
}

interface ProgressCopy {
  title: string
  description: string
  kind: 'working' | 'complete' | 'failed' | 'waiting'
}

function errorMessage(reason: unknown) {
  return reason instanceof Error ? reason.message : '读取后端数据失败。'
}

function storedDataset() {
  return readCurrentDataset<EegDatasetContext>()
}

function eegChannels(info: EegInfo) {
  const selected = info.channel_names.filter((_name, index) => info.channel_types?.[index] === 'eeg')
  return selected.length ? selected : info.channel_names
}

function artifactName(path: string) {
  return path.split('/').pop() ?? path
}

function isEegFile(name: string) {
  return /\.(cnt|edf|set|mat|vhdr)$/i.test(name)
}

function isPreviewable(artifact: Artifact) {
  return /\.(md|markdown|json)$/i.test(artifact.relative_path)
}

function artifactLabel(artifact: Artifact) {
  const haystack = `${artifact.relative_path} ${artifact.description}`.toLowerCase()
  if (haystack.includes('eeg_dataset_summary')) return 'EEG 数据集信息（JSON）'
  if (/\.md|\.markdown/.test(haystack)) return '分析报告（Markdown）'
  if (haystack.includes('erp') || haystack.includes('epoch')) return 'ERP 分析结果'
  if (haystack.includes('psd') || haystack.includes('spectrum')) return '频谱分析结果'
  if (haystack.includes('preprocess') || haystack.includes('continuous')) return '预处理结果'
  return '分析产物'
}

export function progressFor(detail: RunDetail | null): ProgressCopy {
  if (!detail) return {
    title: '正在加载分析任务…',
    description: '正在连接后端并读取数据集状态。',
    kind: 'working',
  }
  const { status, error } = detail.run
  if (status === 'completed') return {
    title: '分析完成',
    description: '已生成的数据概况、报告和图表均来自本次后端分析结果。',
    kind: 'complete',
  }
  if (['failed', 'cancelled', 'max_turns_reached'].includes(status)) return {
    title: '分析失败',
    description: error || '分析未能完成；请重新上传数据并开始一次新的分析。',
    kind: 'failed',
  }
  if (status === 'need_user_input') return {
    title: '分析需要研究参数',
    description: detail.pending_user_input?.question ?? '请在页面下方的运行详情中补充研究参数，提交后分析会自动继续。',
    kind: 'waiting',
  }
  if (status === 'need_permission') return {
    title: '正在处理分析授权…',
    description: '系统正在完成受控操作授权；完成后会自动继续，无需进行页面操作。',
    kind: 'working',
  }

  const latest = detail.steps[detail.steps.length - 1]
  const tool = latest?.plan.tool_name
  if (tool === 'inspect_eeg_bundle') return {
    title: '正在检查数据质量…',
    description: '正在通过 MATLAB/EEGLAB 读取数据集元信息和事件。',
    kind: 'working',
  }
  if (tool === 'apply_continuous_preprocessing') return {
    title: '正在执行 EEGLAB 预处理…',
    description: '正在生成受控的派生数据与质量控制结果。',
    kind: 'working',
  }
  if (tool === 'analyze_erp') return {
    title: '正在执行 ERP 分析…',
    description: '正在读取真实事件标记，进行 epoch、基线校正和事件锁定平均。',
    kind: 'working',
  }
  if (tool === 'write_markdown_report' || tool === 'write_artifact') return {
    title: '正在生成分析结果…',
    description: '正在整理本次分析得到的真实结果和可下载报告。',
    kind: 'working',
  }
  if (latest?.plan.action === 'activate_skill') return {
    title: '正在配置分析方法…',
    description: '正在准备适用于当前 EEG 数据集的分析步骤。',
    kind: 'working',
  }
  if (status === 'created') return {
    title: '分析任务尚未启动',
    description: '后端尚未收到执行请求；请返回 Run 工作台点击“继续执行”。',
    kind: 'waiting',
  }
  return {
    title: '正在加载 EEG 数据…',
    description: '分析已在后台执行，完成后结果会自动出现在这里。',
    kind: 'working',
  }
}

function formatArtifactText(artifact: Artifact, text: string) {
  if (!artifact.relative_path.toLowerCase().endsWith('.json')) return text
  try {
    return JSON.stringify(JSON.parse(text), null, 2)
  } catch {
    return text
  }
}

export default function AnalysisPage() {
  const [searchParams, setSearchParams] = useSearchParams()
  const requestedRunId = searchParams.get('run_id')
  const requestedFileId = searchParams.get('file_id')
  const requestedTab = searchParams.get('tab')
  const initialDataset = useMemo(storedDataset, [])
  const rememberedRunId = useMemo(readCurrentRunId, [])
  const [runId, setRunId] = useState(requestedRunId ?? rememberedRunId ?? initialDataset?.runId ?? '')
  const [tab, setTab] = useState<Tab>(
    requestedTab === 'signal' || requestedTab === 'erp' ? requestedTab : 'processing',
  )
  const [selectedChannels, setSelectedChannels] = useState<string[]>(
    initialDataset?.info ? eegChannels(initialDataset.info) : [],
  )
  const [windowStart, setWindowStart] = useState(0)
  const [windowSize, setWindowSize] = useState(10)
  const [amplitudeZoom, setAmplitudeZoom] = useState(1)
  const [dataset, setDataset] = useState<EegDatasetContext | null>(initialDataset)
  const [info, setInfo] = useState<EegInfo | null>(initialDataset?.info ?? null)
  const [runDetail, setRunDetail] = useState<RunDetail | null>(null)
  const [inspectionSummary, setInspectionSummary] = useState<InspectionSummary | null>(null)
  const [erpResult, setErpResult] = useState<ErpResult | null>(null)
  const [erpResultError, setErpResultError] = useState('')
  const [rawWindow, setRawWindow] = useState<EegRawWindow | null>(null)
  const [selectedArtifactId, setSelectedArtifactId] = useState('')
  const [artifactContent, setArtifactContent] = useState('')
  const [loadingRaw, setLoadingRaw] = useState(false)
  const [loadingArtifact, setLoadingArtifact] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [runError, setRunError] = useState('')
  const [rawError, setRawError] = useState('')
  const [artifactError, setArtifactError] = useState('')

  const loadRun = useCallback(async (targetRunId: string) => {
    if (!targetRunId) return null
    setRefreshing(true)
    try {
      const detail = await getRun(targetRunId)
      setRunDetail(detail)
      setRunError('')
      setCurrentRun(targetRunId)
      return detail
    } catch (reason) {
      setRunError(errorMessage(reason))
      return null
    } finally {
      setRefreshing(false)
    }
  }, [])

  const recoverDeletedRun = useCallback(async () => {
    const runs = await listRuns()
    const fallback = [...runs].sort(
      (left, right) => Date.parse(right.created_at) - Date.parse(left.created_at),
    )[0]
    if (!fallback) {
      clearCurrentRun()
      setRunId('')
      setRunDetail(null)
      setDataset(null)
      setInfo(null)
      setSearchParams({}, { replace: true })
      return
    }
    setCurrentRun(fallback.run_id)
    setRunId(fallback.run_id)
    setSearchParams({ run_id: fallback.run_id }, { replace: true })
  }, [setSearchParams])

  useEffect(() => {
    if (requestedRunId && requestedRunId !== runId) {
      setRunId(requestedRunId)
    }
  }, [requestedRunId, runId])

  useEffect(() => {
    if (!runId) {
      setDataset(null)
      setInfo(null)
      setRunDetail(null)
      setRunError('请先上传 EEG 数据并开始分析。')
      return
    }
    let active = true
    setRunError('')
    setRawError('')
    setArtifactError('')
    setRawWindow(null)
    setSelectedChannels([])
    setWindowStart(0)
    void getRun(runId)
      .then(async detail => {
        if (!active) return
        setRunDetail(detail)
        setCurrentRun(runId)
        const mainFile = detail.files.find(file => isEegFile(file.original_name))
        const fileId = requestedFileId
          ?? (initialDataset?.runId === runId ? initialDataset.fileId : undefined)
          ?? mainFile?.file_id
        if (!fileId) {
          setDataset(null)
          setInfo(null)
          return
        }
        try {
          const parsed = await getEegDataset(runId, fileId)
          if (!active) return
          setDataset(parsed)
          setInfo(parsed.info)
          setSelectedChannels(eegChannels(parsed.info))
          setCurrentRun(runId, parsed)
        } catch (reason) {
          if (!active) return
          setDataset(null)
          setInfo(null)
          setRawError(`暂时无法读取原始波形：${errorMessage(reason)}`)
        }
      })
      .catch(reason => {
        if (!active) return
        void recoverDeletedRun().catch(recoveryReason => {
          if (!active) return
          setRunDetail(null)
          setDataset(null)
          setInfo(null)
          setRunError(`无法恢复当前分析：${errorMessage(recoveryReason ?? reason)}`)
        })
      })
    return () => { active = false }
  }, [initialDataset?.fileId, initialDataset?.runId, recoverDeletedRun, requestedFileId, runId])

  useEffect(() => {
    if (
      !runId
      || runDetail?.run.run_id !== runId
      || ['completed', 'failed', 'cancelled', 'max_turns_reached'].includes(runDetail.run.status)
    ) return
    const source = new EventSource(runEventsUrl(runId))
    const onEvent = () => {
      void loadRun(runId).then(detail => {
        if (detail && ['completed', 'failed', 'cancelled', 'max_turns_reached'].includes(detail.run.status)) {
          source.close()
        }
      })
    }
    const eventTypes = [
      'run.created', 'run.status_changed', 'plan.created', 'skill.activated',
      'permission.requested', 'permission.decided', 'permission.auto_granted',
      'tool.started', 'tool.completed', 'tool.failed', 'artifact.created',
      'verification.completed', 'user_input.requested',
    ]
    eventTypes.forEach(type => source.addEventListener(type, onEvent))
    return () => {
      eventTypes.forEach(type => source.removeEventListener(type, onEvent))
      source.close()
    }
  }, [loadRun, runDetail?.run.run_id, runDetail?.run.status, runId])

  useEffect(() => {
    let active = true
    const summaryArtifact = runDetail?.artifacts.find(
      artifact => /eeg_dataset_summary(?:_[a-f0-9]{12})?\.json$/i.test(artifact.relative_path),
    )
    if (!runDetail || !summaryArtifact) {
      setInspectionSummary(null)
      return () => { active = false }
    }
    void readArtifactText(runDetail.run.run_id, summaryArtifact.artifact_id)
      .then(text => {
        if (active) setInspectionSummary(JSON.parse(text) as InspectionSummary)
      })
      .catch(() => {
        if (active) setInspectionSummary(null)
      })
    return () => { active = false }
  }, [runDetail])

  useEffect(() => {
    let active = true
    const resultArtifact = runDetail?.artifacts.find(
      artifact => /erp_result\.json$/i.test(artifact.relative_path),
    )
    if (!runDetail || !resultArtifact) {
      setErpResult(null)
      setErpResultError('')
      return () => { active = false }
    }
    setErpResultError('')
    void readArtifactText(runDetail.run.run_id, resultArtifact.artifact_id)
      .then(text => {
        if (active) setErpResult(JSON.parse(text) as ErpResult)
      })
      .catch(reason => {
        if (!active) return
        setErpResult(null)
        setErpResultError(errorMessage(reason))
      })
    return () => { active = false }
  }, [runDetail])

  const artifacts = runDetail?.artifacts ?? []
  const previewableArtifacts = artifacts.filter(isPreviewable)
  const selectedArtifact = previewableArtifacts.find(item => item.artifact_id === selectedArtifactId) ?? null

  useEffect(() => {
    if (!selectedArtifactId || !previewableArtifacts.some(item => item.artifact_id === selectedArtifactId)) {
      const preferred = previewableArtifacts.find(item => /\.(md|markdown)$/i.test(item.relative_path))
        ?? previewableArtifacts[0]
      setSelectedArtifactId(preferred?.artifact_id ?? '')
    }
  }, [previewableArtifacts, selectedArtifactId])

  useEffect(() => {
    let active = true
    if (!runDetail || !selectedArtifact) {
      setArtifactContent('')
      return () => { active = false }
    }
    setLoadingArtifact(true)
    setArtifactError('')
    void readArtifactText(runDetail.run.run_id, selectedArtifact.artifact_id)
      .then(text => {
        if (active) setArtifactContent(formatArtifactText(selectedArtifact, text))
      })
      .catch(reason => {
        if (!active) return
        setArtifactContent('')
        setArtifactError(errorMessage(reason))
      })
      .finally(() => { if (active) setLoadingArtifact(false) })
    return () => { active = false }
  }, [runDetail, selectedArtifact])

  useEffect(() => {
    if (tab !== 'signal' || !dataset || !info) return
    const controller = new AbortController()
    const requestedEnd = Math.min(info.duration, windowStart + windowSize)
    if (requestedEnd <= windowStart) return
    setLoadingRaw(true)
    setRawWindow(null)
    setRawError('')
    void getEegRaw(
      dataset.runId,
      dataset.fileId,
      windowStart,
      requestedEnd,
      selectedChannels,
      controller.signal,
    ).then(setRawWindow).catch(reason => {
      if (reason instanceof Error && reason.name === 'AbortError') return
      setRawError(errorMessage(reason))
    }).finally(() => {
      if (!controller.signal.aborted) setLoadingRaw(false)
    })
    return () => controller.abort()
  }, [dataset, info, selectedChannels, tab, windowSize, windowStart])

  const visibleEnd = Math.min(info?.duration ?? windowStart + windowSize, windowStart + windowSize)
  const progress = progressFor(runDetail)
  const mainFile = runDetail?.files.find(file => isEegFile(file.original_name))
  const psdArtifact = artifacts.find(item => /psd|spectrum/i.test(item.relative_path))
  const qualityArtifact = artifacts.find(item => /bad.channel|topograph|quality/i.test(item.relative_path))
  const erpArtifacts = artifacts.filter(item => /erp|epoch/i.test(`${item.relative_path} ${item.description}`))
  const erpPlotArtifact = artifacts.find(
    item => /erp.*(?:plot|conditions|differences)\.png$/i.test(item.relative_path),
  )
  const aggregateConditions = new Set(
    Object.keys(runDetail?.paradigm.erp.aggregates ?? {}),
  )
  const conditionLabel = (condition: string) =>
    runDetail?.paradigm.conditions[condition]?.label ?? condition

  const moveWindow = (direction: -1 | 1) => {
    if (!info) return
    setWindowStart(current => direction < 0
      ? Math.max(0, current - windowSize)
      : Math.min(current + windowSize, Math.max(0, info.duration - 1 / info.sampling_rate)))
  }

  const toggleChannel = (name: string) => {
    if (!info) return
    setSelectedChannels(current => {
      if (current.includes(name)) return current.length === 1 ? current : current.filter(channelName => channelName !== name)
      const selected = new Set([...current, name])
      return info.channel_names.filter(channelName => selected.has(channelName))
    })
  }

  return <div>
    <PageHeader
      eyebrow="Analysis Workspace"
      title="分析工作台"
      description="分析状态、波形与结果都来自后端实时数据和本次生成的真实产物。"
      action={<div className="dataset-context"><span>当前数据集</span><strong>{dataset?.name ?? mainFile?.original_name ?? '尚未选择'}</strong></div>}
    />

    <nav className="workspace-tabs" aria-label="分析内容" data-od-id="analysis-tabs">
      {tabs.map((item, index) => <button className={tab === item.id ? 'active' : ''} onClick={() => setTab(item.id)} key={item.id}>
        <span className="mono">0{index + 1}</span><span><strong>{item.label}</strong><small>{item.helper}</small></span>
      </button>)}
    </nav>

    {!runId && <section className="card empty-analysis run-empty-state">
      <UploadCloud size={24} /><strong>暂无可用分析</strong>
      <p>当前 Run 已不存在，且历史记录中没有可切换的分析。</p>
      <Link className="button primary-button" to="/upload">上传 EEG 数据</Link>
    </section>}
    {runError && <div className="inline-alert error"><AlertCircle size={16} />{runError}</div>}

    {tab === 'processing' && <section className="workspace-panel">
      <section className={`card analysis-status-card ${progress.kind}`} data-od-id="analysis-status">
        <div className="analysis-status-icon">
          {progress.kind === 'complete' ? <CheckCircle2 size={22} /> : ['failed', 'waiting'].includes(progress.kind) ? <AlertCircle size={22} /> : <RotateCw className="spin" size={22} />}
        </div>
        <div><span className="eyebrow">Analysis status</span><h2>{progress.title}</h2><p>{progress.description}</p></div>
        <div className="analysis-status-actions">
          <button className="icon-button" onClick={() => void loadRun(runId)} disabled={!runId || refreshing} aria-label="刷新分析状态"><RefreshCw className={refreshing ? 'spin' : ''} size={16} /></button>
          {progress.kind === 'failed' && <Link className="button primary-button" to="/upload"><UploadCloud size={15} />重新分析</Link>}
          {progress.kind === 'complete' && <Link className="button secondary-button" to={`/report?run_id=${encodeURIComponent(runId)}`}><FileText size={15} />查看报告</Link>}
        </div>
      </section>

      <div className="analysis-metric-grid">
        {[
          ['文件类型', (dataset?.format ?? inspectionSummary?.file_format ?? mainFile?.original_name.split('.').pop() ?? '—').toUpperCase()],
          ['实验范式', runDetail?.paradigm.name ?? '加载中'],
          ['通道数量', info ? `${info.channel_count} 总数 · ${info.eeg_channel_count} EEG · ${info.auxiliary_channel_count} 辅助` : inspectionSummary?.channel_count ? `${inspectionSummary.channel_count} channels` : '加载中'],
          ['采样率', info ? `${Number(info.sampling_rate.toFixed(3))} Hz` : inspectionSummary?.sampling_rate ? `${inspectionSummary.sampling_rate} Hz` : '加载中'],
          ['记录时长', info ? `${info.duration.toFixed(2)} s` : inspectionSummary?.duration_seconds ? `${inspectionSummary.duration_seconds} s` : '加载中'],
        ].map(([label, value]) => <div className="card metric-card" key={label}><span>{label}</span><strong className="mono">{value}</strong></div>)}
      </div>

      <div className="processing-grid user-results-grid">
        <section className="card pipeline-card">
          <div className="card-header compact"><div><span className="eyebrow">Generated results</span><h2>分析产物</h2></div></div>
          {artifacts.length ? <div className="user-artifact-list">{artifacts.map(artifact => <div className="artifact-row" key={artifact.artifact_id}>
            <div>{artifact.artifact_type === 'json' ? <FileJson size={16} /> : /\.(png|jpg|jpeg|svg)$/i.test(artifact.relative_path) ? <ImageIcon size={16} /> : <FileText size={16} />}<strong>{artifactLabel(artifact)}</strong><small>{artifactName(artifact.relative_path)} · {(artifact.size_bytes / 1024).toFixed(1)} KB</small></div>
            <a className="button secondary-button" href={artifactDownloadUrl(artifact.run_id, artifact.artifact_id)} download><Download size={14} />下载</a>
          </div>)}</div> : <div className="empty-analysis"><Activity size={23} /><strong>{progress.kind === 'failed' ? '本次分析未生成可用结果' : '结果生成后会自动显示在这里'}</strong><p>{progress.kind === 'failed' ? '请查看失败原因并重新开始分析。' : '无需前往开发调试页面，后台完成后会写入真实分析产物。'}</p></div>}
        </section>

        <section className="card pipeline-card">
          <div className="card-header compact"><div><span className="eyebrow">Report preview</span><h2>报告与 JSON 结果</h2></div></div>
          {previewableArtifacts.length ? <>
            <select className="form-input artifact-select" value={selectedArtifactId} onChange={event => setSelectedArtifactId(event.target.value)}>
              {previewableArtifacts.map(artifact => <option value={artifact.artifact_id} key={artifact.artifact_id}>{artifactLabel(artifact)} · {artifactName(artifact.relative_path)}</option>)}
            </select>
            {loadingArtifact ? <div className="empty-analysis"><RotateCw className="spin" size={22} /><strong>正在读取分析结果…</strong></div> : artifactError ? <div className="inline-alert error"><AlertCircle size={16} />{artifactError}</div> : selectedArtifact?.relative_path.toLowerCase().endsWith('.json') ? <pre className="json-block analysis-artifact-preview">{artifactContent}</pre> : <div className="markdown-report analysis-artifact-preview"><ReactMarkdown remarkPlugins={[remarkGfm]}>{artifactContent}</ReactMarkdown></div>}
          </> : <div className="empty-analysis"><FileText size={23} /><strong>报告将在分析完成后生成</strong><p>这里不会预填模拟报告或示例数据。</p></div>}
        </section>
      </div>
    </section>}

    {tab === 'signal' && <section className="workspace-panel">
      {rawError && <div className="inline-alert error"><AlertCircle size={16} />{rawError}</div>}
      <div className="analysis-metric-grid">
        {[
          ['数据状态', info ? '已加载' : '加载中'],
          ['采样率', info ? `${Number(info.sampling_rate.toFixed(3))} Hz` : '—'],
          ['显示窗口', `${Number((visibleEnd - windowStart).toFixed(3))} s`],
          ['通道数量', info ? `${info.channel_count} 总数 · ${info.eeg_channel_count} EEG · ${info.auxiliary_channel_count} 辅助` : '—'],
        ].map(([label, value]) => <div className="card metric-card" key={label}><span>{label}</span><strong className="mono">{value}</strong></div>)}
      </div>
      <section className="card waveform-card">
        <div className="card-header waveform-header">
          <div><span className="eyebrow">Signal Viewer</span><h2>EEG 原始波形</h2><p>后端按时间窗口读取真实信号；每个通道独立使用稳健中心、98% 幅度尺度和真实单位。</p></div>
          <details className={`channel-picker ${info ? '' : 'disabled'}`}><summary>{selectedChannels.length} 个通道</summary>{info && <div className="channel-picker-menu">
            <label><input type="checkbox" checked={eegChannels(info).every(name => selectedChannels.includes(name))} onChange={() => setSelectedChannels(eegChannels(info))} /><strong>全部 EEG（默认）</strong></label>
            <div className="channel-picker-group"><span>EEG · µV</span>{info.channel_names.map((name, index) => info.channel_types[index] === 'eeg' && <label key={`${name}-${index}`}><input type="checkbox" checked={selectedChannels.includes(name)} onChange={() => toggleChannel(name)} /><span>{name}</span></label>)}</div>
            {info.auxiliary_channel_count > 0 && <div className="channel-picker-group auxiliary"><span>辅助通道 · 按需选择</span>{info.channel_names.map((name, index) => info.channel_types[index] !== 'eeg' && <label key={`${name}-${index}`}><input type="checkbox" checked={selectedChannels.includes(name)} onChange={() => toggleChannel(name)} /><span>{name} · {info.channel_units[index]}</span></label>)}</div>}
          </div>}</details>
        </div>
        <div className="wave-window-toolbar">
          <div className="window-navigation"><button type="button" onClick={() => moveWindow(-1)} disabled={!info || windowStart <= 0}><ChevronLeft size={15} /></button><label>起始时间 <input className="mono" type="number" min="0" max={info?.duration ?? 0} step="0.1" value={Number(windowStart.toFixed(3))} onChange={event => { const value = Number(event.target.value); const maximum = info ? Math.max(0, info.duration - 1 / info.sampling_rate) : value; if (Number.isFinite(value)) setWindowStart(Math.max(0, Math.min(value, maximum))) }} /> s</label><label>窗口 <select value={windowSize} onChange={event => setWindowSize(Number(event.target.value))}>{[1, 2, 5, 10, 20, 30].map(value => <option key={value} value={value}>{value} s</option>)}</select></label><button type="button" onClick={() => moveWindow(1)} disabled={!info || visibleEnd >= info.duration}><ChevronRight size={15} /></button></div>
          <div className="amplitude-zoom"><span>振幅缩放</span><button type="button" onClick={() => setAmplitudeZoom(value => Math.max(.25, value / 1.5))}><Minus size={14} /></button><strong className="mono">{amplitudeZoom.toFixed(2)}×</strong><button type="button" onClick={() => setAmplitudeZoom(value => Math.min(8, value * 1.5))}><Plus size={14} /></button></div>
        </div>
        <WaveformChart channelNames={rawWindow?.channel_names ?? selectedChannels} channelUnits={rawWindow?.channel_units ?? selectedChannels.map(name => info?.channel_units[info.channel_names.indexOf(name)] ?? 'a.u.')} data={rawWindow?.data} start={rawWindow?.start ?? windowStart} end={rawWindow?.end ?? visibleEnd} amplitudeZoom={amplitudeZoom} loading={loadingRaw} error={rawError} />
        <div className="chart-footer"><span>每条通道显示独立量程与单位</span><span className="mono">显示窗口 {rawWindow?.start.toFixed(3) ?? windowStart.toFixed(3)}–{rawWindow?.end.toFixed(3) ?? visibleEnd.toFixed(3)} s · {rawWindow?.sample_count ?? 0} samples/channel</span></div>
      </section>
      <div className="two-column-grid">
        {[['频谱 / PSD', psdArtifact], ['信号质量', qualityArtifact]].map(([title, artifact]) => <section className="card placeholder-chart" key={String(title)}><div className="card-header compact"><div><span className="eyebrow">Analysis result</span><h2>{String(title)}</h2></div></div>{artifact && typeof artifact !== 'string' ? <><img className="artifact-preview-image" src={artifactDownloadUrl(artifact.run_id, artifact.artifact_id)} alt={artifact.description} /><a className="button secondary-button full-button" href={artifactDownloadUrl(artifact.run_id, artifact.artifact_id)} download><Download size={14} />下载结果</a></> : <div className="empty-analysis"><ImageIcon size={23} /><strong>{runDetail?.run.status === 'completed' ? '本次分析未生成该结果' : '分析完成后如生成该结果，将显示在这里'}</strong><p>不使用占位图或模拟频谱。</p></div>}</section>)}
      </div>
    </section>}

    {tab === 'erp' && <section className="workspace-panel">
      <section className="card waveform-card">
        <div className="card-header"><div><span className="eyebrow">Event-related Potential</span><h2>事件与 ERP 结果</h2><p>展示从本次后端分析中实际读取到的事件统计和 ERP 产物。</p></div></div>
        {erpResult ? <div className="erp-results">
          {isWorkbenchErpResult(erpResult) ? <>
          <div className="analysis-metric-grid erp-metric-grid">
            {[
              ['分析条件', `${Object.keys(erpResult.conditions).filter(name => !aggregateConditions.has(name)).length} 个基础条件`],
              ['统计条目', `${erpResult.components.length} 个组件对比`],
              ['Bootstrap', `${erpResult.bootstrap_iterations} 次`],
              ['探索置换', `${erpResult.permutation_iterations} 次`],
            ].map(([label, value]) => <div className="card metric-card" key={label}><span>{label}</span><strong className="mono">{value}</strong></div>)}
          </div>
          <div className="erp-readiness-grid">
            {Object.entries(erpResult.conditions).map(([condition, count]) => <div key={condition}><span>{conditionLabel(condition)}</span><strong>{count} trials</strong></div>)}
          </div>
          <p className="erp-confidence">推断范围：{erpResult.inference_scope} · 固定随机种子 {erpResult.random_seed}</p>
          {erpResult.components.length > 0 && <div className="user-artifact-list">
            {erpResult.components.slice(0, 12).map((component, index) => <div className="artifact-row" key={`${component.component}-${component.condition}-${index}`}>
              <div><strong>{component.component} · {conditionLabel(component.condition)} vs {conditionLabel(component.reference)}</strong><small>n={component.n_condition} vs {component.n_reference} · d={formatNumber(component.cohens_d, 3)} · Holm p={formatNumber(component.permutation_p_holm, 4)}</small></div>
              <strong className="mono">{formatNumber(component.mean_difference_uv, 3, ' μV')}</strong>
            </div>)}
          </div>}
          </> : <>
          <div className="analysis-metric-grid erp-metric-grid">
            {[
              ['ERP 类型', erpResult.component],
              ['峰值通道', erpResult.channel],
              ['潜伏期', formatNumber(erpResult.latency, 2, ' ms')],
              ['最大幅值', formatNumber(erpResult.amplitude, 3, ' μV')],
            ].map(([label, value]) => <div className="card metric-card" key={label}><span>{label}</span><strong className="mono">{value}</strong></div>)}
          </div>
          <div className="erp-readiness-grid">
            <div><span>事件类型</span><strong>{erpResult.event_type}</strong></div>
            <div><span>检测事件</span><strong>{erpResult.detected_events}</strong></div>
            <div><span>接受 Epoch</span><strong>{erpResult.accepted_epochs}</strong></div>
            <div><span>剔除 Epoch</span><strong>{erpResult.rejected_epochs}</strong></div>
          </div>
          <p className="erp-confidence">{erpResult.confidence}</p>
          </>}
          {erpPlotArtifact ? <figure className="erp-plot-card"><img className="artifact-preview-image" src={artifactDownloadUrl(erpPlotArtifact.run_id, erpPlotArtifact.artifact_id)} alt="真实 ERP 平均波形" /><figcaption>ERP 波形由本次后端 Artifact 生成。</figcaption></figure> : <div className="inline-alert error"><AlertCircle size={16} />ERP 结果存在，但未找到对应的波形图 Artifact。</div>}
          <div className="user-artifact-list">{erpArtifacts.map(artifact => <div className="artifact-row" key={artifact.artifact_id}><div><strong>{artifactLabel(artifact)}</strong><small>{artifactName(artifact.relative_path)}</small></div><a className="button secondary-button" href={artifactDownloadUrl(artifact.run_id, artifact.artifact_id)} download><Download size={14} />下载</a></div>)}</div>
        </div> : erpResultError ? <div className="inline-alert error"><AlertCircle size={16} />ERP 结果文件无法读取：{erpResultError}</div> : <div className="empty-analysis"><Activity size={23} /><strong>{runDetail?.run.status === 'completed' ? '当前Run未执行ERP分析' : '正在等待事件与 ERP 分析结果'}</strong><p>{runDetail?.run.status === 'completed' ? '未检测到 erp_result.json；页面不会绘制任何示例 ERP 或虚构峰值。' : '后台会按当前范式配置完成事件和 ERP 分析，真实 Artifact 生成后自动显示。'}</p>
          {inspectionSummary && <div className="erp-readiness-grid">
            <div><span>已识别事件</span><strong>{inspectionSummary.event_count ?? '—'}</strong></div>
            <div><span>事件类型</span><strong>{inspectionSummary.event_types?.length ?? '—'}</strong></div>
            <div><span>试次数</span><strong>{inspectionSummary.trial_count ?? '—'}</strong></div>
            <div><span>数据时长</span><strong>{inspectionSummary.duration_seconds ? `${inspectionSummary.duration_seconds} s` : '—'}</strong></div>
          </div>}
          {Boolean(inspectionSummary?.event_types?.length) && <div className="event-type-list"><span>事件编码</span><p>{inspectionSummary?.event_types?.join(' · ')}</p></div>}
        </div>}
      </section>
    </section>}
    {runDetail && <RunTracePanel detail={runDetail} onRefresh={() => loadRun(runDetail.run.run_id)} />}
  </div>
}

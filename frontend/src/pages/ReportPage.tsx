import { Bot, Check, Clipboard, Download, FileText, RefreshCw } from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { useNavigate, useSearchParams } from 'react-router-dom'
import remarkGfm from 'remark-gfm'
import {
  Artifact, artifactDownloadUrl, getRun, listRuns, readArtifactText, RunDetail, RunRecord, statusLabel,
} from '../api'
import PageHeader from '../components/PageHeader'
import {
  clearCurrentRun, readCurrentDataset, readCurrentRunId, setCurrentRun,
} from '../currentRun'

interface StoredDataset {
  runId?: string
  name?: string
}

interface InspectionSummary {
  dataset_name?: string
  file_format?: string
  sampling_rate?: number
  channel_count?: number
  channel_names?: string[]
  point_count?: number
  trial_count?: number
  duration_seconds?: number
  time_min_seconds?: number
  time_max_seconds?: number
  event_count?: number
  event_types?: string[]
  declared_bad_channels?: string[]
  reference?: string
  eeglab_version?: string
  matlab_version?: string
  warnings?: string[]
}

function currentDataset(): StoredDataset | null {
  const dataset = readCurrentDataset<StoredDataset & { runId: string }>()
  return dataset?.runId ? dataset : { runId: readCurrentRunId() || undefined }
}

function isPreviewableArtifact(artifact: Artifact) {
  return /\.(md|markdown|json)$/i.test(artifact.relative_path)
}

function artifactName(artifact: Artifact) {
  return artifact.relative_path.split('/').pop() ?? artifact.relative_path
}

function isInspectionReport(artifact: Artifact) {
  return /inspection_report\.(md|markdown)$/i.test(artifact.relative_path)
}

function renderChineseInspectionReport(summary: InspectionSummary, sourceName: string) {
  const list = (values?: string[], fallback = '未报告') =>
    values?.length ? values.map(value => `\`${value}\``).join('、') : fallback
  const value = (item: unknown) => item === undefined || item === null || item === '' ? '未知' : String(item)
  return [
    `# EEG 数据集检查报告：${summary.dataset_name ?? sourceName.replace(/\.[^.]+$/, '')}`,
    '',
    '## 检查背景',
    `- 源文件：\`${sourceName}\``,
    '- 方法：通过 `inspect_eeg_bundle` 调用 MATLAB/EEGLAB 进行只读检查。',
    '- 本次检查未执行滤波、重参考、ICA、分段、伪迹剔除或 ERP 分析。',
    '',
    '## 1. 数据集格式',
    `- 格式：${value(summary.file_format)}`,
    '',
    '## 2. 采样率与通道数量',
    `- 采样率：${value(summary.sampling_rate)} Hz`,
    `- 通道数：${value(summary.channel_count)}`,
    '',
    '## 3. 数据点、试次与时长',
    `- 总数据点数：${value(summary.point_count)}`,
    `- 试次数：${value(summary.trial_count)}`,
    `- 总时长：${value(summary.duration_seconds)} 秒`,
    `- 时间范围：${value(summary.time_min_seconds)}–${value(summary.time_max_seconds)} 秒`,
    '',
    '## 4. 事件数量与类型',
    `- 事件数：${value(summary.event_count)}`,
    `- 事件类型：${list(summary.event_types)}`,
    '',
    '## 5. 通道名称、参考方式与坏通道',
    `- 通道名称：${list(summary.channel_names)}`,
    `- 参考方式：${value(summary.reference)}`,
    `- 已声明坏通道：${list(summary.declared_bad_channels, '无')}`,
    '',
    '## 6. 警告',
    ...(summary.warnings?.length ? summary.warnings.map(item => `- ${item}`) : ['- 检查工具未返回警告。']),
    '',
    '## 执行环境',
    `- EEGLAB 版本：${value(summary.eeglab_version)}`,
    `- MATLAB 版本：${value(summary.matlab_version)}`,
    '- 结构化产物：`artifacts/eeg_dataset_summary_<source-hash>.json`',
    '',
    '## 限制',
    '- 本报告基于受审计检查工具返回的真实元数据。',
    '- 本次 Run 是数据集检查，不包含 ERP 计算；Run 完成不等于 ERP 已生成。',
    '- 事件编码的含义必须结合实验设计说明进行解释。',
    '',
  ].join('\n')
}

function formatArtifactText(artifact: Artifact, text: string) {
  if (!artifact.relative_path.toLowerCase().endsWith('.json')) return text
  try {
    return JSON.stringify(JSON.parse(text), null, 2)
  } catch {
    return text
  }
}

export default function ReportPage() {
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()
  const storedDataset = useMemo(currentDataset, [])
  const requestedRunId = searchParams.get('run_id') ?? ''
  const [runs, setRuns] = useState<RunRecord[]>([])
  const [selectedRunId, setSelectedRunId] = useState(requestedRunId || storedDataset?.runId || '')
  const [detail, setDetail] = useState<RunDetail | null>(null)
  const [selectedArtifactId, setSelectedArtifactId] = useState('')
  const [content, setContent] = useState('')
  const [loadingRuns, setLoadingRuns] = useState(true)
  const [loadingDetail, setLoadingDetail] = useState(false)
  const [loadingArtifact, setLoadingArtifact] = useState(false)
  const [error, setError] = useState('')
  const [copied, setCopied] = useState(false)

  const loadRuns = useCallback(async () => {
    setLoadingRuns(true)
    setError('')
    try {
      const nextRuns = await listRuns()
      const orderedRuns = [...nextRuns].sort(
        (left, right) => Date.parse(right.created_at) - Date.parse(left.created_at),
      )
      setRuns(orderedRuns)
      setSelectedRunId(current => {
        const selected = requestedRunId && orderedRuns.some(run => run.run_id === requestedRunId)
          ? requestedRunId
          : current && orderedRuns.some(run => run.run_id === current)
            ? current
            : orderedRuns.find(run => run.status === 'completed')?.run_id
          ?? orderedRuns[0]?.run_id
          ?? ''
        if (selected) {
          setCurrentRun(selected)
          if (selected !== requestedRunId) setSearchParams({ run_id: selected }, { replace: true })
        } else {
          clearCurrentRun()
          setSearchParams({}, { replace: true })
        }
        return selected
      })
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : '无法读取 Run 列表')
      setRuns([])
      setSelectedRunId('')
      setDetail(null)
    } finally {
      setLoadingRuns(false)
    }
  }, [requestedRunId, setSearchParams])

  useEffect(() => { void loadRuns() }, [loadRuns])

  useEffect(() => {
    let active = true
    if (loadingRuns || !selectedRunId || !runs.some(run => run.run_id === selectedRunId)) {
      setDetail(null)
      setSelectedArtifactId('')
      setContent('')
      return () => { active = false }
    }
    setLoadingDetail(true)
    setError('')
    void getRun(selectedRunId)
      .then(nextDetail => {
        if (!active) return
        setDetail(nextDetail)
        setCurrentRun(nextDetail.run.run_id)
        const previewable = nextDetail.artifacts.filter(isPreviewableArtifact)
        const preferred = previewable.find(item => /\.(md|markdown)$/i.test(item.relative_path))
          ?? previewable[0]
        setSelectedArtifactId(preferred?.artifact_id ?? '')
        setContent('')
      })
      .catch(caught => {
        if (!active) return
        setDetail(null)
        setSelectedArtifactId('')
        setContent('')
        setError(caught instanceof Error ? caught.message : '无法读取 Run 详情')
      })
      .finally(() => {
        if (active) setLoadingDetail(false)
      })
    return () => { active = false }
  }, [loadingRuns, runs, selectedRunId])

  const previewableArtifacts = useMemo(
    () => detail?.artifacts.filter(isPreviewableArtifact) ?? [],
    [detail],
  )
  const selectedArtifact = previewableArtifacts.find(item => item.artifact_id === selectedArtifactId) ?? null

  useEffect(() => {
    let active = true
    if (!detail || !selectedArtifact) {
      setContent('')
      return () => { active = false }
    }
    setLoadingArtifact(true)
    setError('')
    void readArtifactText(detail.run.run_id, selectedArtifact.artifact_id)
      .then(async text => {
        let nextContent = formatArtifactText(selectedArtifact, text)
        if (isInspectionReport(selectedArtifact)) {
          const summaryArtifact = detail.artifacts.find(
            artifact => /eeg_dataset_summary(?:_[a-f0-9]{12})?\.json$/i.test(artifact.relative_path),
          )
          if (summaryArtifact) {
            try {
              const summaryText = await readArtifactText(detail.run.run_id, summaryArtifact.artifact_id)
              const summary = JSON.parse(summaryText) as InspectionSummary
              const sourceName = detail.files.find(file => /\.(cnt|edf|set|mat|vhdr)$/i.test(file.original_name))
                ?.original_name ?? 'EEG 数据集'
              nextContent = renderChineseInspectionReport(summary, sourceName)
            } catch {
              // Keep the original Markdown if the structured sibling artifact is unavailable.
            }
          }
        }
        if (active) setContent(nextContent)
      })
      .catch(caught => {
        if (!active) return
        setContent('')
        setError(caught instanceof Error ? caught.message : '无法读取报告产物')
      })
      .finally(() => {
        if (active) setLoadingArtifact(false)
      })
    return () => { active = false }
  }, [detail, selectedArtifact])

  const copyReport = async () => {
    if (!content) return
    await navigator.clipboard.writeText(content)
    setCopied(true)
  }

  const currentRun = detail?.run
  const datasetName = detail?.files.find(file => /\.(cnt|edf|set|mat|vhdr)$/i.test(file.original_name))
    ?.original_name ?? storedDataset?.name ?? '未关联 EEG 数据集'
  const reportTitle = selectedArtifact
    ? isInspectionReport(selectedArtifact) ? 'EEG 数据集检查报告' : artifactName(selectedArtifact)
    : '尚无可预览报告'

  return <div>
    <PageHeader
      eyebrow="Agent Artifacts"
      title="AI 报告"
      description="直接查看 EEG Agent 分析后生成的真实 Markdown 与 JSON 结果；本页不会在缺少后端产物时伪造报告。"
      action={<button className="button secondary-button" onClick={() => void loadRuns()} disabled={loadingRuns}>
        <RefreshCw size={16} />{loadingRuns ? '正在同步…' : '同步分析'}
      </button>}
    />

    {error && <div className="inline-alert error"><FileText size={16} />{error}</div>}

    <div className="report-layout">
      <article className="card report-document" data-od-id="report-preview">
        <header className="report-cover">
          <div className="report-cover-copy">
            <span className="eyebrow">EEG Agent · 可追溯报告</span>
            <h2>{reportTitle}</h2>
            <p>{selectedArtifact
              ? <>数据集：{datasetName}<br /><span className="report-source-name">原始 Artifact：{artifactName(selectedArtifact)}</span></>
              : '选择一次分析查看 Agent 真实产物'}</p>
          </div>
          <span className={`report-state ${selectedArtifact ? 'ready' : 'empty'}`}>
            {loadingDetail || loadingArtifact ? '读取中' : selectedArtifact ? '真实产物' : '等待生成'}
          </span>
        </header>

        <dl className="report-meta">
          <div><dt>分析对象</dt><dd>{datasetName}</dd></div>
          <div><dt>分析状态</dt><dd>{currentRun ? statusLabel(currentRun.status) : '—'}</dd></div>
          <div><dt>产物时间</dt><dd>{selectedArtifact ? new Date(selectedArtifact.created_at).toLocaleString('zh-CN') : '—'}</dd></div>
        </dl>

        {loadingDetail || loadingArtifact ? <div className="report-body muted-report">
          <section><span>…</span><div><h3>正在读取后端产物</h3><p>正在加载当前分析生成的内容。</p></div></section>
        </div> : selectedArtifact && content
          ? selectedArtifact.relative_path.toLowerCase().endsWith('.json')
            ? <pre className="json-block report-artifact-code">{content}</pre>
            : <div className="report-body markdown-report">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{content}</ReactMarkdown>
            </div>
          : <div className="report-body muted-report">
          <section><span>01</span><div><h3>本次分析尚未生成 Markdown 或 JSON 报告</h3>
            <p>分析完成后，后台生成的报告与结构化结果会自动出现在这里。</p></div></section>
        </div>}
      </article>

      <aside className="report-sidebar">
        <section className="card report-actions-card" data-od-id="report-actions">
          <div className="icon-tile"><FileText size={18} /></div>
          <h2>分析与结果</h2>
          <label className="form-group">
            <span>选择分析</span>
            <select className="form-input" value={selectedRunId} onChange={event => {
              const nextRunId = event.target.value
              setSelectedRunId(nextRunId)
              if (nextRunId) setSearchParams({ run_id: nextRunId }, { replace: true })
            }}
              disabled={loadingRuns || runs.length === 0}>
              {runs.length === 0 && <option value="">暂无分析记录</option>}
              {runs.map(run => <option key={run.run_id} value={run.run_id}>
                {run.goal.goal.slice(0, 32)} · {statusLabel(run.status)}
              </option>)}
            </select>
          </label>
          <label className="form-group">
            <span>选择 Artifact</span>
            <select className="form-input" value={selectedArtifactId}
              onChange={event => setSelectedArtifactId(event.target.value)}
              disabled={previewableArtifacts.length === 0}>
              {previewableArtifacts.length === 0 && <option value="">暂无 Markdown / JSON</option>}
              {previewableArtifacts.map(artifact => <option key={artifact.artifact_id} value={artifact.artifact_id}>
                {artifactName(artifact)}
              </option>)}
            </select>
          </label>
          <button className="button dark-button full-button" disabled={!selectedRunId}
            onClick={() => navigate(`/analysis?run_id=${encodeURIComponent(selectedRunId)}`)}>
            <FileText size={16} />进入分析工作台
          </button>
          {selectedArtifact && detail && <a className="button secondary-button full-button"
            href={artifactDownloadUrl(detail.run.run_id, selectedArtifact.artifact_id)} download>
            <Download size={16} />下载原始产物
          </a>}
          <button className="button secondary-button full-button" disabled={!content} onClick={() => void copyReport()}>
            {copied ? <Check size={16} /> : <Clipboard size={16} />}{copied ? '内容已复制' : '复制报告内容'}
          </button>
        </section>
        <section className="card agent-note" data-od-id="report-agent-note">
          <span className="agent-avatar"><Bot size={18} /></span>
          <div><span className="eyebrow">Agent Note</span><h2>报告来自可追溯分析结果</h2>
            <p>预览内容直接来自后端生成的真实报告或 JSON 结果；用户无需进入开发调试页面。</p></div>
        </section>
      </aside>
    </div>
  </div>
}

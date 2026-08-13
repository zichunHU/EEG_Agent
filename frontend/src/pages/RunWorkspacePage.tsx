import {
  AlertTriangle,
  BarChart3,
  Ban,
  CheckCircle2,
  Download,
  FileText,
  Play,
  RefreshCw,
  Send,
  ShieldCheck,
  XCircle,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import {
  answerInput,
  AgentEvent,
  artifactDownloadUrl,
  cancelRun,
  continueRun,
  decidePermission,
  decideReview,
  getRun,
  runEventsUrl,
  RunDetail,
} from '../api'
import PageHeader from '../components/PageHeader'

const EVENT_NAMES = [
  'run.created',
  'run.status_changed',
  'plan.created',
  'skill.activated',
  'permission.requested',
  'permission.decided',
  'tool.started',
  'fit_ica.progress',
  'tool.completed',
  'tool.failed',
  'verification.completed',
  'user_input.requested',
  'user_input.received',
  'artifact.created',
  'file.uploaded',
  'review.requested',
  'review.decided',
  'dataset_version.created',
]

const TERMINAL_STATUSES = new Set([
  'completed',
  'failed',
  'max_turns_reached',
  'cancelled',
])

const STATUS_LABELS: Record<string, string> = {
  created: '待启动',
  queued: '排队中',
  running: '执行中',
  need_permission: '等待授权',
  need_user_input: '等待输入',
  interrupted: '已中断',
  completed: '已完成',
  failed: '失败',
  max_turns_reached: '达到轮次上限',
  cancelled: '已取消',
}

const EEG_STAGES = [
  ['recording', '数据检查'],
  ['continuous', '推荐配置 / 连续预处理'],
  ['ica', 'ICA 审阅'],
  ['epoch', 'Epoch 审阅'],
  ['analysis', 'ERP / TFR'],
  ['report', '报告'],
] as const

const REVIEW_RISKS: Record<string, string> = {
  recording: '批准后可能裁剪或合并记录，并创建新的不可变数据版本。',
  continuous: '批准后可能执行滤波、重参考、坏道插值或 ASR；原始上传文件不会被覆盖。',
  ica: '批准后只删除你勾选的 ICA 成分。',
  epoch: '批准后只删除你勾选的坏 epoch，并生成 ERP/TFR 数据集。',
  vision: '批准后可能把所选图像证据发送给当前模型。',
}

type ConnectionState = 'connecting' | 'live' | 'reconnecting' | 'polling' | 'settled'

interface IcaProgress {
  started_at: string
  elapsed_time: number
  iteration: number | null
  max_iterations: number
  status: string
  channel_count: number | null
  point_count: number | null
  sampling_rate_hz: number | null
  message: string
}

function parseIcaProgress(data: string): IcaProgress | null {
  try {
    const event = JSON.parse(data) as AgentEvent
    if (event.event_type !== 'fit_ica.progress') return null
    const payload = event.payload
    if (typeof payload.status !== 'string' || typeof payload.elapsed_time !== 'number') return null
    return {
      started_at: typeof payload.started_at === 'string' ? payload.started_at : '',
      elapsed_time: payload.elapsed_time,
      iteration: typeof payload.iteration === 'number' ? payload.iteration : null,
      max_iterations: typeof payload.max_iterations === 'number' ? payload.max_iterations : 512,
      status: payload.status,
      channel_count: typeof payload.channel_count === 'number' ? payload.channel_count : null,
      point_count: typeof payload.point_count === 'number' ? payload.point_count : null,
      sampling_rate_hz: typeof payload.sampling_rate_hz === 'number' ? payload.sampling_rate_hz : null,
      message: typeof payload.message === 'string' ? payload.message : '',
    }
  } catch {
    return null
  }
}

function formatElapsed(seconds: number) {
  const rounded = Math.max(0, Math.floor(seconds))
  const hours = Math.floor(rounded / 3600)
  const minutes = Math.floor((rounded % 3600) / 60)
  const remainder = rounded % 60
  return hours > 0
    ? `${hours}小时 ${minutes}分 ${remainder}秒`
    : `${minutes}分 ${remainder}秒`
}

function icaStatusLabel(status: string) {
  const labels: Record<string, string> = {
    starting: '准备 ICA',
    running: '计算中',
    converged: '已收敛',
    max_iterations_reached: '已达到最大迭代次数',
    completed: '计算完成',
    not_converged: '未收敛',
    failed: '执行失败',
  }
  return labels[status] ?? status
}

function statusLabel(status: string) {
  return STATUS_LABELS[status] ?? status
}

function connectionLabel(state: ConnectionState) {
  if (state === 'settled') return '运行已结束'
  if (state === 'live') return '实时同步'
  if (state === 'reconnecting') return '正在重连'
  if (state === 'polling') return '轮询同步'
  return '正在连接'
}

function actionLabel(step: RunDetail['steps'][number]) {
  if (step.plan.action === 'activate_skill') {
    return step.plan.skill_name ? `/${step.plan.skill_name}` : '激活 Skill'
  }
  return step.plan.tool_name || step.plan.action
}

function formatJson(value: unknown) {
  if (typeof value === 'string') return value
  try {
    return JSON.stringify(value, null, 2) ?? String(value)
  } catch {
    return String(value)
  }
}

function formatTime(value: string) {
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleTimeString('zh-CN')
}

function observationBody(step: RunDetail['steps'][number]) {
  const observation = step.observation
  if (!observation) return null
  if (observation.content !== null && observation.content !== undefined) {
    return observation.content
  }
  return {
    error_code: observation.error_code,
    message: observation.message,
  }
}

function recommendationRows(proposal: Record<string, unknown>) {
  return Object.entries(proposal).filter(([, value]) => {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return false
    return 'value' in (value as Record<string, unknown>)
      && 'rationale' in (value as Record<string, unknown>)
  })
}

export default function RunWorkspacePage() {
  const { runId = '' } = useParams()
  const [detail, setDetail] = useState<RunDetail | null>(null)
  const [answer, setAnswer] = useState('')
  const [loadError, setLoadError] = useState('')
  const [actionError, setActionError] = useState('')
  const [connection, setConnection] = useState<ConnectionState>('connecting')
  const [busyActions, setBusyActions] = useState<string[]>([])
  const [icaProgress, setIcaProgress] = useState<IcaProgress | null>(null)
  const [reviewSelections, setReviewSelections] = useState<Record<string, string[]>>({})
  const [reviewOverrides, setReviewOverrides] = useState<Record<string, string>>({})
  const refreshSequence = useRef(0)
  const pendingActions = useRef(new Set<string>())

  const refresh = useCallback(async () => {
    if (!runId) {
      setLoadError('缺少 Run ID，无法加载工作台。')
      return
    }
    const sequence = ++refreshSequence.current
    try {
      const next = await getRun(runId)
      if (sequence !== refreshSequence.current) return
      setDetail(next)
      localStorage.setItem('eeg-current-run-id', runId)
      setLoadError('')
    } catch (caught) {
      if (sequence !== refreshSequence.current) return
      setLoadError(caught instanceof Error ? caught.message : 'Run 加载失败')
    }
  }, [runId])

  useEffect(() => {
    setDetail(null)
    setAnswer('')
    setActionError('')
    setLoadError('')
    setIcaProgress(null)
    void refresh()
  }, [refresh])

  useEffect(() => {
    if (!runId) return
    const restoredStatus = detail?.run.status
    if (restoredStatus && TERMINAL_STATUSES.has(restoredStatus)) {
      setConnection('settled')
      return
    }

    let disposed = false
    let source: EventSource | null = null
    let reconnectTimer: number | undefined
    let refreshTimer: number | undefined
    let pollingTimer: number | undefined
    let failures = 0
    let lastEventId = 0
    const maxReconnects = 3

    const scheduleRefresh = () => {
      if (refreshTimer !== undefined) window.clearTimeout(refreshTimer)
      refreshTimer = window.setTimeout(() => {
        refreshTimer = undefined
        void refresh()
      }, 120)
    }

    const startPolling = () => {
      if (disposed || pollingTimer !== undefined) return
      setConnection('polling')
      void refresh()
      pollingTimer = window.setInterval(() => void refresh(), 3000)
    }

    const connect = () => {
      if (disposed) return
      setConnection(failures === 0 ? 'connecting' : 'reconnecting')
      source = new EventSource(runEventsUrl(runId, lastEventId))

      source.onopen = () => {
        if (!disposed) setConnection('live')
      }

      const handleEvent = (event: Event) => {
        const message = event as MessageEvent
        const parsedId = Number(message.lastEventId)
        if (Number.isFinite(parsedId) && parsedId > lastEventId) lastEventId = parsedId
        if (message.type === 'fit_ica.progress') {
          const progress = parseIcaProgress(String(message.data))
          if (progress) setIcaProgress(progress)
        }
        scheduleRefresh()
      }
      EVENT_NAMES.forEach(name => source?.addEventListener(name, handleEvent))

      source.onerror = () => {
        source?.close()
        source = null
        if (disposed) return
        failures += 1
        if (failures > maxReconnects) {
          startPolling()
          return
        }
        setConnection('reconnecting')
        reconnectTimer = window.setTimeout(connect, Math.min(1000 * (2 ** (failures - 1)), 5000))
      }
    }

    connect()
    return () => {
      disposed = true
      source?.close()
      if (reconnectTimer !== undefined) window.clearTimeout(reconnectTimer)
      if (refreshTimer !== undefined) window.clearTimeout(refreshTimer)
      if (pollingTimer !== undefined) window.clearInterval(pollingTimer)
    }
  }, [runId, refresh, detail?.run.status])

  const act = useCallback(async (key: string, operation: () => Promise<unknown>) => {
    if (pendingActions.current.has(key)) return
    pendingActions.current.add(key)
    setBusyActions(current => [...current, key])
    setActionError('')
    try {
      await operation()
      await refresh()
    } catch (caught) {
      setActionError(caught instanceof Error ? caught.message : '操作失败')
    } finally {
      pendingActions.current.delete(key)
      setBusyActions(current => current.filter(item => item !== key))
    }
  }, [refresh])

  const run = detail?.run
  const terminal = run ? TERMINAL_STATUSES.has(run.status) : false
  const rawOnlyDataset = Boolean(detail?.files.some(file => /\.(edf|mat)$/i.test(file.original_name)))
  const canContinue = run
    ? ['created', 'interrupted'].includes(run.status) && !rawOnlyDataset
    : false
  const canCancel = Boolean(run && !terminal)
  const permission = detail?.pending_permission
  const userInput = detail?.pending_user_input
  const reportArtifact = useMemo(
    () => detail?.artifacts.find(item => item.relative_path.toLowerCase().endsWith('.md')),
    [detail],
  )
  const anyActionBusy = busyActions.length > 0

  const submitReview = (review: NonNullable<RunDetail['reviews']>[number], decision: 'approve' | 'reject') => {
    const selected = reviewSelections[review.review_id] ?? review.selected_candidate_ids
    let overrides: Record<string, unknown> = review.config_overrides
    const rawOverrides = reviewOverrides[review.review_id]
    if (rawOverrides?.trim()) {
      const parsed = JSON.parse(rawOverrides)
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        throw new Error('高级参数覆盖必须是 JSON 对象')
      }
      overrides = parsed as Record<string, unknown>
    }
    return decideReview(runId, review, decision, selected, overrides)
  }

  if (!runId) {
    return <div>
      <PageHeader
        eyebrow="Agent Run"
        title="Run 工作台"
        description="缺少 Run ID，无法恢复这次 Agent 运行。"
      />
      <div className="inline-alert error"><AlertTriangle size={16} />请从历史记录或上传完成页重新打开 Run。</div>
    </div>
  }

  if (!detail || !run) {
    return <div>
      <PageHeader
        eyebrow="Agent Run"
        title="正在恢复 Run"
        description={`正在从后端读取 ${runId} 的持久化状态、执行步骤与产物。`}
        action={<button className="icon-button" onClick={() => void refresh()} aria-label="刷新 Run"><RefreshCw size={17} /></button>}
      />
      {loadError
        ? <div className="inline-alert error"><AlertTriangle size={16} />{loadError}</div>
        : <section className="card run-card">正在加载 Agent 工作台…</section>}
    </div>
  }

  return <div>
    <PageHeader
      eyebrow="Auditable Agent Run"
      title="Run 工作台"
      description={`实时查看 Planner、Skill、Tool、权限与 Artifact。Run ID：${run.run_id}`}
      action={<div className="topbar-actions">
        <span className={`status-pill ${terminal ? '' : 'neutral'}`}><span className="status-dot" />{statusLabel(run.status)}</span>
        <span className={`status-pill ${connection === 'live' ? '' : 'neutral'}`}><span className="status-dot" />{connectionLabel(connection)}</span>
        <button className="icon-button" onClick={() => void refresh()} aria-label="刷新 Run"><RefreshCw size={17} /></button>
      </div>}
    />

    {loadError && <div className="inline-alert error"><AlertTriangle size={16} />状态同步失败：{loadError}</div>}
    {actionError && <div className="inline-alert error"><AlertTriangle size={16} />{actionError}</div>}

    <div className="run-stat-grid">
      <div className="card"><strong>{run.turn_count}</strong><span>Planner 轮次</span></div>
      <div className="card"><strong>{detail.active_skills.length}</strong><span>已激活 Skills</span></div>
      <div className="card"><strong>{detail.artifacts.length}</strong><span>Artifacts</span></div>
    </div>

    {icaProgress && <section className="card run-card ica-progress-card" aria-live="polite">
      <div className="card-header compact">
        <div><span className="eyebrow">ICA Progress</span><h2>独立成分分析进度</h2></div>
        <span className={`status-pill ${icaProgress.status === 'failed' ? 'danger' : ''}`}>
          <span className="status-dot" />{icaStatusLabel(icaProgress.status)}
        </span>
      </div>
      <div className="ica-progress-summary">
        <strong>{icaProgress.iteration === null ? '等待首轮迭代' : `第 ${icaProgress.iteration} / ${icaProgress.max_iterations} 轮`}</strong>
        <span>已运行 {formatElapsed(icaProgress.elapsed_time)}</span>
      </div>
      {icaProgress.iteration === null
        ? <progress className="ica-progress-bar" aria-label="ICA 正在准备" />
        : <progress
          className="ica-progress-bar"
          aria-label="ICA 迭代进度"
          max={icaProgress.max_iterations}
          value={icaProgress.iteration}
        />}
      <div className="ica-progress-metadata">
        <span>通道：{icaProgress.channel_count ?? '读取中'}</span>
        <span>数据点：{icaProgress.point_count?.toLocaleString('zh-CN') ?? '读取中'}</span>
        <span>采样率：{icaProgress.sampling_rate_hz ? `${icaProgress.sampling_rate_hz} Hz` : '读取中'}</span>
        <span>开始：{icaProgress.started_at ? formatTime(icaProgress.started_at) : '读取中'}</span>
      </div>
      {icaProgress.message && <code className="ica-progress-message">{icaProgress.message}</code>}
    </section>}

    <section className="card run-card">
      <div className="card-header compact"><div><span className="eyebrow">EEG Pipeline</span><h2>分阶段分析工作台</h2></div></div>
      <div className="stage-strip">
        {EEG_STAGES.map(([key, label]) => {
          const reviewed = (detail.reviews ?? []).some(item => item.kind === key && item.status === 'approved')
          const pending = (detail.reviews ?? []).some(item => item.kind === key && item.status === 'pending')
          const derived = (detail.dataset_versions ?? []).some(item => item.stage.startsWith(key))
          return <div className={`stage-item ${derived || reviewed ? 'done' : pending ? 'pending' : ''}`} key={key}>
            <span>{derived || reviewed ? '✓' : pending ? '!' : '○'}</span>{label}
          </div>
        })}
      </div>
      {(detail.reviews ?? []).filter(item => item.status === 'pending').map(review =>
        <div className="review-card" key={review.review_id}>
          <div className="review-card-content">
            <strong>科学 Review：{review.kind.toUpperCase()} 待确认</strong>
            <p>当前数据版本：{review.parent_version_id ?? '原始上传数据'}</p>
            <p>配置哈希：{review.proposal_hash.slice(0, 12)}…</p>
            <p>执行配置哈希：{review.execution_config_hash.slice(0, 12)}…</p>
            <div className="inline-alert"><ShieldCheck size={16} />{REVIEW_RISKS[review.kind] ?? '请核对方案及其影响后再决定。'}</div>
            {recommendationRows(review.proposal).length > 0
              ? <div className="recommendation-grid">
                {recommendationRows(review.proposal).map(([name, raw]) => {
                  const item = raw as Record<string, unknown>
                  return <article key={name}>
                    <span className="mono">{name}</span>
                    <strong>{formatJson(item.value)}</strong>
                    <p>{String(item.rationale)}</p>
                    <small>置信度 {Math.round(Number(item.confidence) * 100)}% · 备选 {formatJson(item.alternatives)}</small>
                  </article>
                })}
              </div>
              : <pre className="json-block">{formatJson(review.proposal)}</pre>}
            {review.candidate_ids.length > 0 && ['continuous', 'ica', 'epoch'].includes(review.kind) &&
              <fieldset className="candidate-review">
                <legend>选择最终要剔除的候选（默认一个也不剔除）</legend>
                {review.candidate_ids.map(candidate => {
                  const selected = reviewSelections[review.review_id] ?? review.selected_candidate_ids
                  return <label key={candidate}>
                    <input
                      type="checkbox"
                      checked={selected.includes(candidate)}
                      onChange={event => setReviewSelections(current => {
                        const existing = current[review.review_id] ?? review.selected_candidate_ids
                        return {
                          ...current,
                          [review.review_id]: event.target.checked
                            ? [...existing, candidate]
                            : existing.filter(item => item !== candidate),
                        }
                      })}
                    />
                    <span>{candidate}</span>
                  </label>
                })}
              </fieldset>}
            {review.kind === 'continuous' && <label className="review-overrides">
              <span>高级参数覆盖（JSON，可留空）</span>
              <textarea
                value={reviewOverrides[review.review_id] ?? ''}
                onChange={event => setReviewOverrides(current => ({
                  ...current,
                  [review.review_id]: event.target.value,
                }))}
                placeholder={'例如 {"analysis_lowpass_hz": 40, "asr_enabled": false}'}
              />
            </label>}
          </div>
          <div className="topbar-actions">
            <button disabled={anyActionBusy} onClick={() => void act(`review:${review.review_id}:reject`, () => submitReview(review, 'reject'))}>拒绝</button>
            <button className="primary-button" disabled={anyActionBusy} onClick={() => void act(`review:${review.review_id}:approve`, () => submitReview(review, 'approve'))}>确认方案</button>
          </div>
        </div>,
      )}
    </section>

    <section className="card run-card">
      <div className="card-header compact"><div><span className="eyebrow">Objective</span><h2>分析目标</h2></div></div>
      <p className="run-goal">{run.goal.goal}</p>
      <small className="muted-line">报告受众：{run.goal.audience || '未指定'} · 最大轮次：{run.max_turns}</small>
    </section>

    <div className="run-action-row">
      {canContinue && <button
        className="button primary-button"
        disabled={anyActionBusy}
        onClick={() => void act(`continue:${runId}`, () => continueRun(runId))}
      ><Play size={15} />继续执行</button>}
      {canCancel && <button
        className="button danger-button"
        disabled={anyActionBusy}
        onClick={() => void act(`cancel:${runId}`, () => cancelRun(runId))}
      ><Ban size={15} />取消 Run</button>}
      {reportArtifact && <a
        className="button secondary-button"
        href={artifactDownloadUrl(runId, reportArtifact.artifact_id)}
      ><Download size={15} />下载报告</a>}
      {detail.artifacts.length > 0 && <Link
        className="button secondary-button"
        to={`/analysis?run_id=${encodeURIComponent(runId)}`}
      ><BarChart3 size={15} />查看分析结果</Link>}
      {reportArtifact && <Link
        className="button primary-button"
        to={`/report?run_id=${encodeURIComponent(runId)}`}
      ><FileText size={15} />查看 AI 报告</Link>}
      {rawOnlyDataset && <Link className="button secondary-button" to="/analysis">
        <FileText size={15} />查看真实波形
      </Link>}
    </div>

    {permission && <section className="permission-card" aria-live="polite">
      <h2><ShieldCheck size={18} />系统权限批准：{permission.tool_name}</h2>
      <p>{permission.reason}</p>
      <small className="muted-line">风险等级：{permission.risk_level}</small>
      <small className="muted-line">影响范围：仅执行下方列出的规范化工具输入；Run 级授权也只复用相同输入哈希。此处不是科学参数 Review，原始上传文件保持只读。</small>
      <pre className="json-block">{formatJson(permission.tool_input)}</pre>
      <div className="run-action-row">
        <button
          className="button primary-button"
          disabled={anyActionBusy}
          onClick={() => void act(
            `permission:${permission.request_id}`,
            () => decidePermission(permission.request_id, 'approve', 'once'),
          )}
        ><CheckCircle2 size={15} />允许一次</button>
        <button
          className="button secondary-button"
          disabled={anyActionBusy}
          onClick={() => void act(
            `permission:${permission.request_id}`,
            () => decidePermission(permission.request_id, 'approve', 'run'),
          )}
        ><ShieldCheck size={15} />本 Run 允许</button>
        <button
          className="button danger-button"
          disabled={anyActionBusy}
          onClick={() => void act(
            `permission:${permission.request_id}`,
            () => decidePermission(permission.request_id, 'reject'),
          )}
        ><XCircle size={15} />拒绝</button>
      </div>
    </section>}

    {userInput && <section className="card run-card" aria-live="polite">
      <div className="card-header compact"><div><span className="eyebrow">User Input</span><h2>Agent 需要补充信息</h2></div></div>
      <p className="run-goal">{userInput.question}</p>
      <div className="answer-row">
        <input
          value={answer}
          onChange={event => setAnswer(event.target.value)}
          onKeyDown={event => {
            if (event.key !== 'Enter' || event.nativeEvent.isComposing || !answer.trim() || anyActionBusy) return
            event.preventDefault()
            const submitted = answer.trim()
            void act(`input:${userInput.request_id}`, async () => {
              await answerInput(runId, userInput.request_id, submitted)
              setAnswer('')
            })
          }}
          placeholder="输入给 Agent 的补充信息"
          aria-label="给 Agent 的补充信息"
        />
        <button
          className="button primary-button"
          disabled={!answer.trim() || anyActionBusy}
          onClick={() => {
            const submitted = answer.trim()
            void act(`input:${userInput.request_id}`, async () => {
              await answerInput(runId, userInput.request_id, submitted)
              setAnswer('')
            })
          }}
        ><Send size={15} />提交</button>
      </div>
    </section>}

    <div className="run-detail-grid">
      <section>
        <h2 className="section-title">执行轨迹</h2>
        <div className="timeline">
          {detail.steps.map(step => {
            const isToolStep = Boolean(step.plan.tool_name)
            const body = observationBody(step)
            return <article className="timeline-item" key={step.step_id}>
              <div className="timeline-header">
                <strong>#{step.sequence} {actionLabel(step)}</strong>
                <small>{formatTime(step.created_at)}</small>
              </div>
              <p>{step.plan.reasoning_summary}</p>
              {isToolStep && <div>
                <small className="muted-line">Tool 输入</small>
                <pre className="json-block">{formatJson(step.plan.tool_input)}</pre>
              </div>}
              {step.observation && <div>
                <small className="muted-line">
                  Tool {['error', 'failed', 'denied'].includes(step.observation.status) ? '错误' : '输出'}
                  {step.observation.error_code ? ` · ${step.observation.error_code}` : ''}
                </small>
                <pre className={`observation ${step.observation.status}`}>{formatJson(body)}</pre>
                {step.observation.truncated && <small className="muted-line">输出过长，后端已截断显示。</small>}
              </div>}
              {step.verification && <div>
                <small className="muted-line">
                  Verifier：{step.verification.status} · {step.verification.reasoning_summary}
                </small>
                {step.verification.missing_requirements.length > 0 && <pre className="observation">
                  {formatJson({ missing_requirements: step.verification.missing_requirements })}
                </pre>}
              </div>}
            </article>
          })}
          {detail.steps.length === 0 && <div className="card run-card">尚未产生执行步骤。点击“继续执行”后，Planner 轨迹会显示在这里。</div>}
        </div>
      </section>

      <aside className="run-side-stack">
        <section className="card run-card">
          <div className="card-header compact"><div><span className="eyebrow">Skills</span><h2>已激活能力</h2></div></div>
          <div className="tag-list">
            {detail.active_skills.length
              ? detail.active_skills.map(skill => <span className="tag" key={skill}>/{skill}</span>)
              : <span className="muted-line">尚未激活 Skill</span>}
          </div>
        </section>

        <section className="card run-card">
          <div className="card-header compact"><div><span className="eyebrow">Uploads</span><h2>上传文件</h2></div></div>
          {detail.files.length
            ? detail.files.map(file => <p className="file-row" key={file.file_id}>
              <span>{file.original_name}</span>
              <small>{Math.ceil(file.size_bytes / 1024)} KB</small>
            </p>)
            : <span className="muted-line">尚未上传文件</span>}
        </section>

        <section className="card run-card">
          <div className="card-header compact"><div><span className="eyebrow">Artifacts</span><h2>分析产物</h2></div></div>
          {detail.artifacts.length
            ? detail.artifacts.map(artifact => <div className="artifact-row" key={artifact.artifact_id}>
              <div>
                <strong>{artifact.description || artifact.relative_path.split('/').pop()}</strong>
                <small>{artifact.relative_path} · {Math.ceil(artifact.size_bytes / 1024)} KB</small>
              </div>
              <a
                className="button secondary-button"
                href={artifactDownloadUrl(runId, artifact.artifact_id)}
              ><Download size={14} />下载</a>
            </div>)
            : <span className="muted-line">尚无产物</span>}
        </section>
      </aside>
    </div>

    {run.final_response && <section className="card run-card success-panel">
      <div className="card-header compact"><div><span className="eyebrow">Final</span><h2>最终响应</h2></div></div>
      <p>{run.final_response}</p>
    </section>}

    {run.error && <section className="card run-card">
      <div className="card-header compact"><div><span className="eyebrow">Run Error</span><h2>运行错误</h2></div><AlertTriangle size={18} /></div>
      <pre className="observation error">{run.error}</pre>
    </section>}

    {terminal && !run.final_response && !run.error && <section className="card run-card">
      <FileText size={18} />
      <p className="muted-line">Run 已结束，后端没有返回最终文本响应。可在右侧检查并下载已生成的 Artifact。</p>
    </section>}
  </div>
}

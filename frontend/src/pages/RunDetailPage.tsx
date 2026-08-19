import {
  AlertTriangle, Ban, CheckCircle, Download, Play, RefreshCw, Send, XCircle,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { useParams } from 'react-router-dom'
import {
  answerInput, cancelRun, continueRun, decidePermission, getRun, RunDetail, statusLabel,
} from '../api'

const eventNames = [
  'run.status_changed', 'plan.created', 'skill.activated', 'permission.requested',
  'permission.decided', 'tool.started', 'tool.completed', 'tool.failed',
  'verification.completed', 'user_input.requested', 'user_input.received',
  'artifact.created', 'file.uploaded',
]

function actionLabel(step: RunDetail['steps'][number]) {
  if (step.plan.action === 'activate_skill') return `/${step.plan.skill_name}`
  return step.plan.tool_name || step.plan.action
}

export default function RunDetailPage() {
  const { runId = '' } = useParams()
  const [detail, setDetail] = useState<RunDetail | null>(null)
  const [answer, setAnswer] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const refresh = useCallback(async () => {
    if (!runId) return
    try {
      setDetail(await getRun(runId))
      setError('')
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : '加载失败')
    }
  }, [runId])

  useEffect(() => { void refresh() }, [refresh])

  useEffect(() => {
    if (!runId) return
    const source = new EventSource(`/api/runs/${runId}/events`)
    const reload = () => void refresh()
    eventNames.forEach(name => source.addEventListener(name, reload))
    return () => source.close()
  }, [runId, refresh])

  const act = async (operation: () => Promise<unknown>) => {
    setBusy(true)
    setError('')
    try {
      await operation()
      await refresh()
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : '操作失败')
    } finally {
      setBusy(false)
    }
  }

  const run = detail?.run
  const canContinue = run ? ['created', 'interrupted'].includes(run.status) : false
  const canCancel = run ? !['completed', 'failed', 'max_turns_reached', 'cancelled'].includes(run.status) : false
  const terminal = run ? ['completed', 'failed', 'max_turns_reached', 'cancelled'].includes(run.status) : false
  const reportArtifact = useMemo(
    () => detail?.artifacts.find(item => item.relative_path.endsWith('.md')),
    [detail],
  )

  if (!detail || !run) return <div className="card run-card">{error || '加载中...'}</div>

  return <div>
    <div className="run-detail-header">
      <div><span className="eyebrow">Run Detail</span><h1>Run 详情</h1><p className="mono">{run.run_id}</p></div>
      <div className="topbar-actions">
        <span className={`status-pill ${terminal ? '' : 'neutral'}`}><span className="status-dot" />{statusLabel(run.status)}</span>
        <button className="icon-button" onClick={() => void refresh()} aria-label="刷新"><RefreshCw size={17} /></button>
      </div>
    </div>

    {error && <div className="inline-alert error"><AlertTriangle size={16} />{error}</div>}

    <div className="run-stat-grid">
      <div className="card"><strong>{run.turn_count}</strong><span>Planner 轮次</span></div>
      <div className="card"><strong>{detail.active_skills.length}</strong><span>已激活 Skills</span></div>
      <div className="card"><strong>{detail.artifacts.length}</strong><span>Artifacts</span></div>
    </div>

    <section className="card run-card">
      <div className="card-header compact"><div><span className="eyebrow">Objective</span><h2>目标</h2></div></div>
      <p className="run-goal">{run.goal.goal}</p>
      <small className="muted-line">受众：{run.goal.audience || '未指定'}</small>
    </section>

    <div className="run-action-row">
      {canContinue && <button className="button primary-button" disabled={busy} onClick={() => void act(() => continueRun(runId))}><Play size={15} />继续</button>}
      {canCancel && <button className="button danger-button" disabled={busy} onClick={() => void act(() => cancelRun(runId))}><Ban size={15} />取消</button>}
      {reportArtifact && <a className="button secondary-button" href={`/api/runs/${runId}/artifacts/${reportArtifact.artifact_id}`}><Download size={15} />下载报告</a>}
    </div>

    {detail.pending_permission && <section className="permission-card">
      <h2><AlertTriangle size={18} />权限请求：{detail.pending_permission.tool_name}</h2>
      <p>{detail.pending_permission.reason}</p>
      <pre className="json-block">{JSON.stringify(detail.pending_permission.tool_input, null, 2)}</pre>
      <div className="run-action-row">
        <button className="button primary-button" disabled={busy} onClick={() => void act(() => decidePermission(detail.pending_permission!.request_id, 'approve', 'once'))}><CheckCircle size={15} />允许一次</button>
        <button className="button secondary-button" disabled={busy} onClick={() => void act(() => decidePermission(detail.pending_permission!.request_id, 'approve', 'run'))}>本 Run 允许</button>
        <button className="button danger-button" disabled={busy} onClick={() => void act(() => decidePermission(detail.pending_permission!.request_id, 'reject'))}><XCircle size={15} />拒绝</button>
      </div>
    </section>}

    {detail.pending_user_input && <section className="card run-card">
      <div className="card-header compact"><div><span className="eyebrow">User Input</span><h2>Agent 需要补充信息</h2></div></div>
      <p className="run-goal">{detail.pending_user_input.question}</p>
      <div className="answer-row"><input value={answer} onChange={event => setAnswer(event.target.value)} />
        <button className="button primary-button" disabled={!answer.trim() || busy} onClick={() => void act(async () => {
          await answerInput(runId, detail.pending_user_input!.request_id, answer.trim())
          setAnswer('')
        })}><Send size={15} />提交</button></div>
    </section>}

    <div className="run-detail-grid">
      <section>
        <h2 className="section-title">执行轨迹</h2>
        <div className="timeline">
          {detail.steps.map(step => <article className="timeline-item" key={step.step_id}>
            <div className="timeline-header"><strong>#{step.sequence} {actionLabel(step)}</strong><small>{new Date(step.created_at).toLocaleTimeString('zh-CN')}</small></div>
            <p>{step.plan.reasoning_summary}</p>
            {step.observation && <pre className={`observation ${step.observation.status}`}>{JSON.stringify(step.observation.content ?? step.observation.message, null, 2)}</pre>}
            {step.verification && <small>Verifier：{step.verification.status} · {step.verification.reasoning_summary}</small>}
          </article>)}
          {detail.steps.length === 0 && <div className="card run-card">尚未产生执行步骤。</div>}
        </div>
      </section>

      <aside className="run-side-stack">
        <section className="card run-card"><div className="card-header compact"><div><span className="eyebrow">Skills</span><h2>Skills</h2></div></div>
          <div className="tag-list">{detail.active_skills.length ? detail.active_skills.map(skill => <span className="tag" key={skill}>/{skill}</span>) : <span className="muted-line">尚未激活 Skill</span>}</div></section>
        <section className="card run-card"><div className="card-header compact"><div><span className="eyebrow">Uploads</span><h2>上传文件</h2></div></div>
          {detail.files.length ? detail.files.map(file => <p className="file-row" key={file.file_id}>{file.original_name}<small>{Math.ceil(file.size_bytes / 1024)} KB</small></p>) : <span className="muted-line">尚未上传文件</span>}</section>
        <section className="card run-card"><div className="card-header compact"><div><span className="eyebrow">Artifacts</span><h2>Artifacts</h2></div></div>
          {detail.artifacts.length ? detail.artifacts.map(artifact => <div className="artifact-row" key={artifact.artifact_id}><div><strong>{artifact.description}</strong><small>{artifact.relative_path}</small></div><a className="button secondary-button" href={`/api/runs/${runId}/artifacts/${artifact.artifact_id}`}><Download size={14} />下载</a></div>) : <span className="muted-line">尚无产物</span>}</section>
      </aside>
    </div>

    {run.final_response && <section className="card run-card success-panel"><div className="card-header compact"><div><span className="eyebrow">Final</span><h2>最终响应</h2></div></div><p>{run.final_response}</p></section>}
  </div>
}

import { AlertTriangle, Ban, CheckCircle, Download, Play, RefreshCw, XCircle } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { useParams } from 'react-router-dom'
import {
  answerInput, cancelRun, continueRun, decidePermission, getRun, RunDetail,
  statusBadgeClass, statusLabel,
} from '../api'

const eventNames = [
  'run.status_changed', 'plan.created', 'skill.activated', 'permission.requested',
  'permission.decided', 'tool.started', 'tool.completed', 'tool.failed', 'verification.completed',
  'user_input.requested', 'user_input.received', 'artifact.created', 'file.uploaded',
]

export default function RunDetailPage() {
  const { runId = '' } = useParams()
  const [detail, setDetail] = useState<RunDetail | null>(null)
  const [answer, setAnswer] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const refresh = useCallback(async () => {
    if (!runId) return
    try { setDetail(await getRun(runId)); setError('') }
    catch (caught) { setError(caught instanceof Error ? caught.message : '加载失败') }
  }, [runId])

  useEffect(() => { void refresh() }, [refresh])
  useEffect(() => {
    if (!runId) return
    const source = new EventSource(`/api/runs/${runId}/events`)
    const reload = () => void refresh()
    eventNames.forEach(name => source.addEventListener(name, reload))
    // EventSource automatically reconnects and sends Last-Event-ID after transient failures.
    return () => source.close()
  }, [runId, refresh])

  const act = async (operation: () => Promise<unknown>) => {
    setBusy(true); setError('')
    try { await operation(); await refresh() }
    catch (caught) { setError(caught instanceof Error ? caught.message : '操作失败') }
    finally { setBusy(false) }
  }
  if (!detail) return <div className="card">{error || '加载中…'}</div>
  const run = detail.run
  const canContinue = ['created', 'interrupted'].includes(run.status)
  const canCancel = !['completed', 'failed', 'max_turns_reached', 'cancelled'].includes(run.status)

  return <div>
    <div className="page-header header-row"><div><h2>Run 详情</h2><p className="mono">{run.run_id}</p></div>
      <div className="button-row"><span className={`badge ${statusBadgeClass(run.status)}`}>{statusLabel(run.status)}</span>
        <button className="btn btn-sm btn-secondary" onClick={() => void refresh()}><RefreshCw size={14} /></button></div></div>
    {error && <div className="card error-text"><AlertTriangle size={16} />{error}</div>}

    <div className="grid-3"><div className="stat-card"><div className="stat-value">{run.turn_count}</div><div className="stat-label">Planner 轮次</div></div>
      <div className="stat-card"><div className="stat-value">{detail.active_skills.length}</div><div className="stat-label">已激活 Skills</div></div>
      <div className="stat-card"><div className="stat-value">{detail.artifacts.length}</div><div className="stat-label">Artifacts</div></div></div>

    <div className="card"><div className="card-title">目标</div><p>{run.goal.goal}</p><small>受众：{run.goal.audience || '未指定'}</small></div>
    <div className="button-row action-bar">{canContinue && <button disabled={busy} className="btn btn-primary"
      onClick={() => void act(() => continueRun(runId))}><Play size={15} />继续</button>}
      {canCancel && <button disabled={busy} className="btn btn-danger" onClick={() => void act(() => cancelRun(runId))}><Ban size={15} />取消</button>}</div>

    {detail.pending_permission && <div className="permission-card"><h4><AlertTriangle size={16} />权限请求：{detail.pending_permission.tool_name}</h4>
      <p>{detail.pending_permission.reason}</p><pre className="json-block">{JSON.stringify(detail.pending_permission.tool_input, null, 2)}</pre>
      <div className="button-row"><button className="btn btn-primary" disabled={busy} onClick={() => void act(() =>
        decidePermission(detail.pending_permission!.request_id, 'approve', 'once'))}><CheckCircle size={14} />允许一次</button>
        <button className="btn btn-secondary" disabled={busy} onClick={() => void act(() =>
          decidePermission(detail.pending_permission!.request_id, 'approve', 'run'))}>本 Run 允许</button>
        <button className="btn btn-danger" disabled={busy} onClick={() => void act(() =>
          decidePermission(detail.pending_permission!.request_id, 'reject'))}><XCircle size={14} />拒绝</button></div></div>}

    {detail.pending_user_input && <div className="card"><div className="card-title">Agent 需要补充信息</div><p>{detail.pending_user_input.question}</p>
      <div className="answer-row"><input className="form-input" value={answer} onChange={event => setAnswer(event.target.value)} />
        <button className="btn btn-primary" disabled={!answer.trim() || busy} onClick={() => void act(async () => {
          await answerInput(runId, detail.pending_user_input!.request_id, answer.trim()); setAnswer('')
        })}>提交</button></div></div>}

    <div className="grid-2"><div><h3 className="section-title">执行轨迹</h3><div className="timeline">{detail.steps.map(step => <div className="timeline-item" key={step.step_id}>
      <div className="timeline-header"><span className="timeline-tool">#{step.sequence} {step.plan.action === 'activate_skill' ? `/${step.plan.skill_name}` : step.plan.tool_name || step.plan.action}</span>
        <small>{new Date(step.created_at).toLocaleTimeString('zh-CN')}</small></div><p className="timeline-thought">{step.plan.reasoning_summary}</p>
      {step.observation && <pre className={`observation ${step.observation.status}`}>{JSON.stringify(step.observation.content ?? step.observation.message, null, 2)}</pre>}
      {step.verification && <small>Verifier：{step.verification.status} · {step.verification.reasoning_summary}</small>}
    </div>)}</div></div>
      <div><h3 className="section-title">Skills 与产物</h3><div className="card"><div className="tag-list">{detail.active_skills.length ? detail.active_skills.map(skill =>
        <span className="badge badge-info" key={skill}>/{skill}</span>) : <span className="muted">尚未激活 Skill</span>}</div></div>
        <div className="card"><div className="card-title">上传文件</div>{detail.files.map(file => <p key={file.file_id}>{file.original_name} <small>{Math.ceil(file.size_bytes / 1024)} KB</small></p>)}</div>
        <div className="card"><div className="card-title">Artifacts</div>{detail.artifacts.length === 0 ? <p className="muted">尚无产物</p> : detail.artifacts.map(artifact =>
          <div className="artifact-row" key={artifact.artifact_id}><div><strong>{artifact.description}</strong><small>{artifact.relative_path}</small></div>
            <a className="btn btn-sm btn-secondary" href={`/api/runs/${runId}/artifacts/${artifact.artifact_id}`}><Download size={13} />下载</a></div>)}</div>
      </div></div>
    {run.final_response && <div className="card success-panel"><div className="card-title">最终响应</div><p>{run.final_response}</p></div>}
  </div>
}

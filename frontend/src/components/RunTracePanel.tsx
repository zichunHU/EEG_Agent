import { AlertCircle, CheckCircle2, ChevronDown, FileText, Send, ShieldCheck } from 'lucide-react'
import { useEffect, useState } from 'react'
import {
  answerInput, artifactDownloadUrl, decidePermission, RunDetail, statusLabel,
} from '../api'

interface RunTracePanelProps {
  detail: RunDetail
  onRefresh: () => Promise<unknown> | void
}

function pretty(value: unknown) {
  return JSON.stringify(value, null, 2)
}

function shouldExpand(status: string) {
  return status !== 'completed'
}

export default function RunTracePanel({ detail, onRefresh }: RunTracePanelProps) {
  const [open, setOpen] = useState(shouldExpand(detail.run.status))
  const [answer, setAnswer] = useState('')
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    setOpen(shouldExpand(detail.run.status))
  }, [detail.run.run_id, detail.run.status])

  const submitInput = async () => {
    const pending = detail.pending_user_input
    if (!pending || !answer.trim()) return
    setBusy('input')
    setError('')
    try {
      await answerInput(detail.run.run_id, pending.request_id, answer.trim())
      setAnswer('')
      await onRefresh()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '研究参数提交失败')
    } finally {
      setBusy('')
    }
  }

  const permission = async (decision: 'approve' | 'reject') => {
    const pending = detail.pending_permission
    if (!pending) return
    setBusy(`permission:${decision}`)
    setError('')
    try {
      await decidePermission(pending.request_id, decision, 'run')
      await onRefresh()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '授权操作失败')
    } finally {
      setBusy('')
    }
  }

  return <section className={`card run-trace-panel ${open ? 'open' : ''}`}>
    <button className="run-trace-toggle" type="button" aria-expanded={open} onClick={() => setOpen(value => !value)}>
      <span><span className="eyebrow">Audit trail</span><strong>运行详情</strong>
        <small>{statusLabel(detail.run.status)} · {detail.steps.length} 个步骤 · {detail.artifacts.length} 个产物</small></span>
      <ChevronDown size={18} />
    </button>
    {open && <div className="run-trace-content">
      {error && <div className="inline-alert error"><AlertCircle size={16} />{error}</div>}
      {detail.pending_user_input && <section className="run-input-card">
        <div><AlertCircle size={18} /><span><strong>需要补充研究参数</strong><p>{detail.pending_user_input.question}</p></span></div>
        <textarea className="form-input" rows={4} value={answer} onChange={event => setAnswer(event.target.value)}
          placeholder="在这里输入研究参数；提交后任务会自动恢复。" disabled={Boolean(busy)} />
        <button className="button primary-button" type="button" disabled={!answer.trim() || Boolean(busy)}
          onClick={() => void submitInput()}><Send size={15} />{busy === 'input' ? '正在提交…' : '提交并继续分析'}</button>
      </section>}
      {detail.pending_permission && <section className="run-input-card">
        <div><ShieldCheck size={18} /><span><strong>等待受控操作授权</strong>
          <p>{detail.pending_permission.tool_name}：{detail.pending_permission.reason}</p></span></div>
        <pre className="json-block">{pretty(detail.pending_permission.tool_input)}</pre>
        <div className="run-action-row">
          <button className="button primary-button" type="button" disabled={Boolean(busy)}
            onClick={() => void permission('approve')}>批准本次 Run</button>
          <button className="button secondary-button" type="button" disabled={Boolean(busy)}
            onClick={() => void permission('reject')}>拒绝</button>
        </div>
      </section>}

      <dl className="run-trace-summary">
        <div><dt>分析目标</dt><dd>{detail.run.goal.goal}</dd></div>
        <div><dt>活跃 Skill</dt><dd>{detail.active_skills.join('、') || '尚未激活'}</dd></div>
        <div><dt>上传文件</dt><dd>{detail.files.map(file => `${file.original_name} (${file.size_bytes} B)`).join('、') || '无'}</dd></div>
        <div><dt>最终响应</dt><dd>{detail.run.final_response ?? detail.run.error ?? '尚未生成'}</dd></div>
      </dl>

      <div className="run-step-list">
        {detail.steps.map(step => <details key={step.step_id}>
          <summary>
            <span className="mono">#{step.sequence}</span>
            <strong>{step.plan.tool_name ?? step.plan.skill_name ?? step.plan.action}</strong>
            {step.observation?.status === 'success'
              ? <CheckCircle2 size={15} />
              : step.observation?.status === 'error' ? <AlertCircle size={15} /> : null}
          </summary>
          <div className="run-step-body">
            <section><h4>Planner 决策</h4><p>{step.plan.reasoning_summary}</p><pre className="json-block">{pretty(step.plan)}</pre></section>
            {step.observation && <section><h4>Tool 输出 / Observation</h4><pre className="json-block">{pretty(step.observation)}</pre></section>}
            {step.verification && <section><h4>Verifier</h4><pre className="json-block">{pretty(step.verification)}</pre></section>}
          </div>
        </details>)}
        {!detail.steps.length && <div className="empty-analysis"><FileText size={20} /><strong>尚无执行步骤</strong></div>}
      </div>

      <section className="run-artifact-links"><h3>Artifact</h3>
        {detail.artifacts.length ? detail.artifacts.map(artifact =>
          <a key={artifact.artifact_id} href={artifactDownloadUrl(detail.run.run_id, artifact.artifact_id)} download>
            {artifact.relative_path.split('/').pop()} <small>{artifact.description}</small>
          </a>,
        ) : <p>尚未生成 Artifact。</p>}
      </section>
    </div>}
  </section>
}

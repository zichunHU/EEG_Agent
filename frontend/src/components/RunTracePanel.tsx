import { AlertCircle, CheckCircle2, ChevronDown, FileText, Send, ShieldCheck, XCircle } from 'lucide-react'
import { useEffect, useState } from 'react'
import {
  answerInput, artifactDownloadUrl, decidePermission, decideReview, ReviewRequest, RunDetail, statusLabel,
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

const reviewRisk: Record<ReviewRequest['kind'], string> = {
  recording: '可能裁剪或合并原始记录；批准后会创建新的不可变数据版本。',
  continuous: '可能执行滤波、重参考、坏道插值或 ASR；原始文件不会被覆盖。',
  ica: '批准后只会删除你勾选的 ICA 成分，并创建新的数据版本。',
  epoch: '批准后只会删除你勾选的坏 epoch，并生成 ERP/TFR 数据集。',
  vision: '批准后，所选图像证据可能发送给当前已验证的多模态模型。',
}

export default function RunTracePanel({ detail, onRefresh }: RunTracePanelProps) {
  const [open, setOpen] = useState(shouldExpand(detail.run.status))
  const [answer, setAnswer] = useState('')
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [reviewSelections, setReviewSelections] = useState<Record<string, string[]>>({})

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

  const permission = async (decision: 'approve' | 'reject', scope?: 'once' | 'run') => {
    const pending = detail.pending_permission
    if (!pending) return
    setBusy(`permission:${decision}`)
    setError('')
    try {
      await decidePermission(pending.request_id, decision, scope)
      await onRefresh()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '授权操作失败')
    } finally {
      setBusy('')
    }
  }

  const review = async (pending: ReviewRequest, decision: 'approve' | 'reject') => {
    setBusy(`review:${pending.review_id}:${decision}`)
    setError('')
    try {
      await decideReview(
        detail.run.run_id,
        pending,
        decision,
        reviewSelections[pending.review_id] ?? pending.selected_candidate_ids,
      )
      await onRefresh()
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '科学审核提交失败')
    } finally {
      setBusy('')
    }
  }

  const pendingReviews = (detail.reviews ?? []).filter(item => item.status === 'pending')
  const versions = detail.dataset_versions ?? []
  const latestVersion = versions[versions.length - 1]?.version_id ?? '原始上传数据'

  return <section className={`card run-trace-panel ${open ? 'open' : ''}`}>
    <button className="run-trace-toggle" type="button" aria-expanded={open} onClick={() => setOpen(value => !value)}>
      <span><span className="eyebrow">Audit trail</span><strong>运行详情</strong>
        <small>{statusLabel(detail.run.status)} · {detail.steps.length} 个步骤 · {detail.artifacts.length} 个产物</small></span>
      <ChevronDown size={18} />
    </button>
    {open && <div className="run-trace-content">
      {error && <div className="inline-alert error"><AlertCircle size={16} />{error}</div>}
      {pendingReviews.map(pending => {
        const selected = reviewSelections[pending.review_id] ?? pending.selected_candidate_ids
        return <section className="run-input-card review-card" key={pending.review_id} aria-label={`${pending.kind} Review Card`}>
          <div><AlertCircle size={18} /><span><strong>科学 Review：{pending.kind.toUpperCase()}</strong>
            <p>当前数据版本：{pending.parent_version_id ?? latestVersion}</p></span></div>
          <div className="inline-alert"><ShieldCheck size={16} />{reviewRisk[pending.kind]}</div>
          <div>
            <strong>模型提出的方案</strong>
            <pre className="json-block">{pretty(pending.proposal)}</pre>
          </div>
          {pending.candidate_ids.length > 0 && <fieldset className="candidate-review">
            <legend>选择批准后真正应用的候选项（不勾选表示不删除候选）</legend>
            {pending.candidate_ids.map(candidate => <label key={candidate}>
              <input
                type="checkbox"
                checked={selected.includes(candidate)}
                onChange={event => setReviewSelections(current => ({
                  ...current,
                  [pending.review_id]: event.target.checked
                    ? [...selected, candidate]
                    : selected.filter(item => item !== candidate),
                }))}
              />
              <span>{candidate}</span>
            </label>)}
          </fieldset>}
          <div className="run-action-row">
            <button className="button primary-button" type="button" disabled={Boolean(busy)}
              onClick={() => void review(pending, 'approve')}>
              <CheckCircle2 size={15} />Approve 并继续
            </button>
            <button className="button danger-button" type="button" disabled={Boolean(busy)}
              onClick={() => void review(pending, 'reject')}>
              <XCircle size={15} />Reject
            </button>
          </div>
        </section>
      })}
      {detail.pending_user_input && <section className="run-input-card">
        <div><AlertCircle size={18} /><span><strong>需要补充研究参数</strong><p>{detail.pending_user_input.question}</p></span></div>
        <textarea className="form-input" rows={4} value={answer} onChange={event => setAnswer(event.target.value)}
          placeholder="在这里输入研究参数；提交后任务会自动恢复。" disabled={Boolean(busy)} />
        <button className="button primary-button" type="button" disabled={!answer.trim() || Boolean(busy)}
          onClick={() => void submitInput()}><Send size={15} />{busy === 'input' ? '正在提交…' : '提交并继续分析'}</button>
      </section>}
      {detail.pending_permission && <section className="run-input-card">
        <div><ShieldCheck size={18} /><span><strong>系统权限批准</strong>
          <p>{detail.pending_permission.tool_name}：{detail.pending_permission.reason}</p></span></div>
        <pre className="json-block">{pretty(detail.pending_permission.tool_input)}</pre>
        <small>影响范围：仅当前规范化工具输入；“本 Run 允许”只复用相同工具与相同输入哈希，高风险工具仍只允许一次。此操作不是科学参数 Review。</small>
        <div className="run-action-row">
          <button className="button primary-button" type="button" disabled={Boolean(busy)}
            onClick={() => void permission('approve', 'once')}>允许一次</button>
          <button className="button secondary-button" type="button" disabled={Boolean(busy)}
            onClick={() => void permission('approve', 'run')}>本 Run 允许</button>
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

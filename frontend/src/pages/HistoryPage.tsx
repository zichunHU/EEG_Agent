import {
  ArrowUpRight, BarChart3, CalendarDays, CheckSquare2, FileText, Search,
  SlidersHorizontal, Trash2, X,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  artifactDownloadUrl, deleteRuns, getRun, listRuns, RunDetail, statusLabel,
} from '../api'
import PageHeader from '../components/PageHeader'
import { reconcileCurrentRunAfterDeletion } from '../currentRun'

interface HistoryItem {
  id: string
  name: string
  date: string
  dataset: string
  status: string
  report: boolean
  detail: RunDetail
}

type DeleteIntent =
  | { mode: 'selected'; ids: string[] }
  | { mode: 'all' }

function analysisType(detail: RunDetail) {
  const goal = detail.run.goal.goal.toLowerCase()
  if (goal.includes('预处理') || goal.includes('preprocess')) return '数据处理'
  if (detail.steps.some(step => step.plan.tool_name === 'inspect_eeg_bundle')) return 'EEG 数据检查'
  return '原始信号浏览'
}

function userStage(detail: RunDetail) {
  if (detail.run.status === 'completed') return '分析完成'
  if (['failed', 'cancelled', 'max_turns_reached'].includes(detail.run.status)) return '分析失败'
  const tool = detail.steps[detail.steps.length - 1]?.plan.tool_name
  if (tool === 'inspect_eeg_bundle') return '正在检查数据质量'
  if (tool === 'apply_continuous_preprocessing') return '正在执行 EEGLAB 预处理'
  if (tool === 'write_markdown_report' || tool === 'write_artifact') return '正在生成分析结果'
  return detail.run.status === 'created' ? '等待开始分析' : '正在准备分析'
}

function mapRun(detail: RunDetail): HistoryItem {
  const mainFile = detail.files.find(file => /\.(cnt|edf|set|mat|vhdr)$/i.test(file.original_name))
  return {
    id: detail.run.run_id,
    name: detail.run.goal.goal,
    date: new Date(detail.run.created_at).toLocaleString('zh-CN'),
    dataset: mainFile?.original_name ?? '尚未上传数据集',
    status: detail.run.status,
    report: Boolean(detail.run.final_response)
      || detail.artifacts.some(artifact => artifact.relative_path.toLowerCase().endsWith('.md')),
    detail,
  }
}

function formatBytes(bytes: number) {
  if (bytes < 1024) return `${bytes} B`
  const units = ['KB', 'MB', 'GB']
  let value = bytes / 1024
  let unit = units[0]
  for (let index = 1; index < units.length && value >= 1024; index += 1) {
    value /= 1024
    unit = units[index]
  }
  return `${value.toFixed(value >= 10 ? 1 : 2)} ${unit}`
}

export default function HistoryPage() {
  const navigate = useNavigate()
  const [items, setItems] = useState<HistoryItem[]>([])
  const [source, setSource] = useState<'loading' | 'api' | 'error'>('loading')
  const [query, setQuery] = useState('')
  const [status, setStatus] = useState('all')
  const [detailItem, setDetailItem] = useState<HistoryItem | null>(null)
  const [checkedIds, setCheckedIds] = useState<Set<string>>(new Set())
  const [deleteIntent, setDeleteIntent] = useState<DeleteIntent | null>(null)
  const [confirmation, setConfirmation] = useState('')
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  const load = useCallback(async () => {
    setSource('loading')
    setError('')
    try {
      const runs = await listRuns()
      const details = await Promise.all(runs.map(run => getRun(run.run_id)))
      setItems(details.map(mapRun))
      setSource('api')
    } catch (caught) {
      setSource('error')
      setError(caught instanceof Error ? caught.message : '无法读取运行记录')
    }
  }, [])

  useEffect(() => { void load() }, [load])

  const filtered = useMemo(() => items.filter(item => {
    const matchesQuery = `${item.name} ${item.dataset}`.toLowerCase().includes(query.toLowerCase())
    return matchesQuery && (status === 'all' || item.status === status)
  }), [items, query, status])
  const visibleIds = filtered.map(item => item.id)
  const allVisibleChecked = visibleIds.length > 0 && visibleIds.every(id => checkedIds.has(id))
  const selectedEegFile = detailItem?.detail.files.find(file =>
    /\.(cnt|edf|set|mat|vhdr)$/i.test(file.original_name),
  )

  const toggleVisible = () => {
    setCheckedIds(current => {
      const next = new Set(current)
      if (allVisibleChecked) visibleIds.forEach(id => next.delete(id))
      else visibleIds.forEach(id => next.add(id))
      return next
    })
  }

  const toggleOne = (id: string) => {
    setCheckedIds(current => {
      const next = new Set(current)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  const closeConfirm = () => {
    if (busy) return
    setDeleteIntent(null)
    setConfirmation('')
  }

  const confirmDelete = async () => {
    if (!deleteIntent) return
    setBusy(true)
    setError('')
    setMessage('')
    try {
      const result = deleteIntent.mode === 'all'
        ? await deleteRuns({ mode: 'all', confirmation: '清空全部' })
        : await deleteRuns({ mode: 'selected', run_ids: deleteIntent.ids })
      const removed = new Set(result.deleted_run_ids)
      const remaining = items.filter(item => !removed.has(item.id))
      setItems(remaining)
      setCheckedIds(current => new Set([...current].filter(id => !removed.has(id))))
      if (detailItem && removed.has(detailItem.id)) setDetailItem(null)
      reconcileCurrentRunAfterDeletion(
        result.deleted_run_ids,
        remaining.map(item => ({
          run_id: item.id,
          created_at: item.detail.run.created_at,
        })),
      )
      setDeleteIntent(null)
      setConfirmation('')
      const warning = result.warnings.length ? `；${result.warnings.join('；')}` : ''
      setMessage(`已永久删除 ${result.deleted_count} 条记录，释放 ${formatBytes(result.reclaimed_bytes)}${warning}`)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : '删除历史记录失败')
    } finally {
      setBusy(false)
    }
  }

  return <div>
    <PageHeader
      eyebrow="Research Archive"
      title="历史记录"
      description="查找和管理过去的分析任务；删除会同时移除上传数据、工作区与分析产物。"
      action={<span className={`status-pill ${source === 'api' ? '' : 'neutral'}`}><span className="status-dot" />{source === 'loading' ? '正在同步' : source === 'api' ? '已连接运行记录' : '后端连接失败'}</span>}
    />
    <section className="card history-panel" data-od-id="history-table">
      <div className="history-toolbar">
        <label className="search-field"><Search size={16} /><input value={query} onChange={event => setQuery(event.target.value)} placeholder="搜索任务或数据集名称" /></label>
        <label className="filter-field"><SlidersHorizontal size={15} /><select value={status} onChange={event => setStatus(event.target.value)}><option value="all">全部状态</option><option value="created">待启动</option><option value="queued">排队中</option><option value="running">执行中</option><option value="need_permission">等待授权</option><option value="need_user_input">等待输入</option><option value="completed">已完成</option><option value="failed">失败</option><option value="cancelled">已取消</option></select></label>
        <button className="button secondary-button" type="button" disabled><CalendarDays size={15} />全部时间</button>
      </div>
      <div className="history-management-bar">
        <button className="button secondary-button" type="button" onClick={toggleVisible} disabled={!visibleIds.length || busy}><CheckSquare2 size={15} />{allVisibleChecked ? '取消当前全选' : '全选筛选结果'}</button>
        <span>已选择 {checkedIds.size} 条</span>
        <div>
          <button className="button danger-outline-button" type="button" disabled={!checkedIds.size || busy} onClick={() => setDeleteIntent({ mode: 'selected', ids: [...checkedIds] })}><Trash2 size={15} />删除所选</button>
          <button className="button danger-button" type="button" disabled={!items.length || busy} onClick={() => setDeleteIntent({ mode: 'all' })}><Trash2 size={15} />清空全部</button>
        </div>
      </div>
      {source === 'error' && <div className="inline-alert error"><FileText size={16} />{error || '无法读取后端运行记录，请确认 API 服务已启动。'}</div>}
      {source !== 'error' && error && <div className="inline-alert error"><FileText size={16} />{error}</div>}
      {message && <div className="inline-alert success"><CheckSquare2 size={16} />{message}</div>}
      <div className="history-table-wrap">
        <table>
          <thead><tr><th className="checkbox-cell"><input type="checkbox" aria-label="全选当前筛选结果" checked={allVisibleChecked} onChange={toggleVisible} /></th><th>分析名称</th><th>上传时间</th><th>数据集</th><th>状态</th><th>分析进度</th><th>分析结果</th><th /></tr></thead>
          <tbody>{filtered.map(item => <tr key={item.id} className={checkedIds.has(item.id) ? 'selected-row' : ''}>
            <td className="checkbox-cell"><input type="checkbox" aria-label={`选择 ${item.name}`} checked={checkedIds.has(item.id)} onChange={() => toggleOne(item.id)} /></td>
            <td><strong>{item.name}</strong></td><td>{item.date}</td><td className="mono">{item.dataset}</td><td><span className={`table-status ${item.status}`}>{statusLabel(item.status)}</span></td><td>{userStage(item.detail)}</td><td>{item.detail.artifacts.length} 个结果</td>
            <td><div className="table-row-actions"><button className="table-action danger" type="button" onClick={() => setDeleteIntent({ mode: 'selected', ids: [item.id] })} aria-label={`删除 ${item.name}`}><Trash2 size={15} /></button><button className="table-action" type="button" onClick={() => setDetailItem(item)} aria-label={`查看 ${item.name}`}><ArrowUpRight size={16} /></button></div></td>
          </tr>)}</tbody>
        </table>
        {source !== 'loading' && filtered.length === 0 && <div className="table-empty">{items.length ? '没有符合当前筛选条件的运行记录。' : '历史记录已清空。'}</div>}
      </div>
    </section>

    {detailItem && <div className="drawer-backdrop" onMouseDown={event => event.target === event.currentTarget && setDetailItem(null)}><aside className="history-drawer" role="dialog" aria-modal="true" aria-labelledby="history-detail-title"><header><div><span className="eyebrow">Analysis Record</span><h2 id="history-detail-title">分析详情</h2></div><button className="icon-button" onClick={() => setDetailItem(null)} aria-label="关闭"><X size={17} /></button></header><div className="drawer-body"><div><span>分析名称</span><strong>{detailItem.name}</strong></div><div><span>数据集</span><strong className="mono">{detailItem.detail.files.map(file => file.original_name).join('、') || '尚未上传'}</strong></div><div><span>状态</span><strong>{statusLabel(detailItem.status)}</strong></div><div><span>分析进度</span><strong>{userStage(detailItem.detail)}</strong></div><div><span>分析产物</span><strong>{detailItem.detail.artifacts.length ? detailItem.detail.artifacts.map(artifact => <a key={artifact.artifact_id} href={artifactDownloadUrl(detailItem.id, artifact.artifact_id)}>{artifact.relative_path.split('/').pop()}</a>) : '尚未生成结果'}</strong></div><div><span>分析说明</span><strong>{detailItem.detail.run.final_response ?? detailItem.detail.run.error ?? '分析仍在后台进行。'}</strong></div></div><div className="run-action-row">{selectedEegFile && <button className="button primary-button" onClick={() => navigate(`/analysis?run_id=${encodeURIComponent(detailItem.id)}&file_id=${encodeURIComponent(selectedEegFile.file_id)}`)}><BarChart3 size={16} />查看分析</button>}<button className="button secondary-button" onClick={() => navigate(`/report?run_id=${encodeURIComponent(detailItem.id)}`)}><FileText size={16} />查看报告</button><button className="button danger-outline-button" onClick={() => setDeleteIntent({ mode: 'selected', ids: [detailItem.id] })}><Trash2 size={16} />删除记录</button></div><p className="honest-note">以上状态与结果均直接来自后端分析记录。</p></aside></div>}

    {deleteIntent && <div className="modal-backdrop" onMouseDown={event => event.target === event.currentTarget && closeConfirm()}><section className="confirm-dialog" role="alertdialog" aria-modal="true" aria-labelledby="delete-dialog-title"><div className="confirm-icon"><Trash2 size={20} /></div><h2 id="delete-dialog-title">{deleteIntent.mode === 'all' ? '永久清空全部历史？' : deleteIntent.ids.length === 1 ? '永久删除这条记录？' : `永久删除 ${deleteIntent.ids.length} 条记录？`}</h2><p>数据库记录、上传文件、工作区和分析产物都会被删除，操作无法恢复。排队中或执行中的任务不会被删除。</p>{deleteIntent.mode === 'all' && <label className="confirm-input"><span>请输入“清空全部”确认</span><input autoFocus value={confirmation} onChange={event => setConfirmation(event.target.value)} placeholder="清空全部" /></label>}<div className="confirm-actions"><button className="button secondary-button" type="button" onClick={closeConfirm} disabled={busy}>取消</button><button className="button danger-button" type="button" onClick={() => void confirmDelete()} disabled={busy || (deleteIntent.mode === 'all' && confirmation !== '清空全部')}><Trash2 size={15} />{busy ? '正在删除…' : '确认永久删除'}</button></div></section></div>}
  </div>
}

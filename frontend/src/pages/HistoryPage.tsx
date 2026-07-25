import { ArrowUpRight, BarChart3, CalendarDays, FileText, Search, SlidersHorizontal, X } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  artifactDownloadUrl, getRun, listRuns, RunDetail, statusLabel,
} from '../api'
import PageHeader from '../components/PageHeader'

interface HistoryItem {
  id: string
  name: string
  date: string
  dataset: string
  status: string
  type: string
  report: boolean
  detail: RunDetail
}

function analysisType(detail: RunDetail) {
  const goal = detail.run.goal.goal.toLowerCase()
  if (goal.includes('预处理') || goal.includes('preprocess')) return '数据处理'
  if (detail.steps.some(step => step.plan.tool_name === 'inspect_eeg_dataset')) return 'EEG 数据检查'
  return '原始信号浏览'
}

function userStage(detail: RunDetail) {
  if (detail.run.status === 'completed') return '分析完成'
  if (['failed', 'cancelled', 'max_turns_reached'].includes(detail.run.status)) return '分析失败'
  const tool = detail.steps[detail.steps.length - 1]?.plan.tool_name
  if (tool === 'inspect_eeg_dataset') return '正在检查数据质量'
  if (tool === 'preprocess_continuous_eeg') return '正在执行 EEGLAB 预处理'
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
    type: analysisType(detail),
    report: Boolean(detail.run.final_response)
      || detail.artifacts.some(artifact => artifact.relative_path.toLowerCase().endsWith('.md')),
    detail,
  }
}

export default function HistoryPage() {
  const navigate = useNavigate()
  const [items, setItems] = useState<HistoryItem[]>([])
  const [source, setSource] = useState<'loading' | 'api' | 'error'>('loading')
  const [query, setQuery] = useState('')
  const [status, setStatus] = useState('all')
  const [selected, setSelected] = useState<HistoryItem | null>(null)

  useEffect(() => {
    let active = true
    void listRuns()
      .then(runs => Promise.all(runs.map(run => getRun(run.run_id))))
      .then(details => {
        if (!active) return
        setItems(details.map(mapRun))
        setSource('api')
      })
      .catch(() => {
        if (active) setSource('error')
      })
    return () => { active = false }
  }, [])

  const filtered = useMemo(() => items.filter(item => {
    const matchesQuery = `${item.name} ${item.dataset}`.toLowerCase().includes(query.toLowerCase())
    return matchesQuery && (status === 'all' || item.status === status)
  }), [items, query, status])
  const selectedEegFile = selected?.detail.files.find(file =>
    /\.(cnt|edf|set|mat|vhdr)$/i.test(file.original_name),
  )

  return <div>
    <PageHeader eyebrow="Research Archive" title="历史记录" description="查找过去的分析任务、数据集和报告状态，保留从原始数据到最终结论的科研追溯链。" action={<span className={`status-pill ${source === 'api' ? '' : 'neutral'}`}><span className="status-dot" />{source === 'loading' ? '正在同步' : source === 'api' ? '已连接运行记录' : '后端连接失败'}</span>} />
    <section className="card history-panel" data-od-id="history-table">
      <div className="history-toolbar"><label className="search-field"><Search size={16} /><input value={query} onChange={event => setQuery(event.target.value)} placeholder="搜索任务或数据集名称" /></label><label className="filter-field"><SlidersHorizontal size={15} /><select value={status} onChange={event => setStatus(event.target.value)}><option value="all">全部状态</option><option value="created">待启动</option><option value="running">执行中</option><option value="need_permission">等待授权</option><option value="need_user_input">等待输入</option><option value="completed">已完成</option><option value="failed">失败</option></select></label><button className="button secondary-button"><CalendarDays size={15} />全部时间</button></div>
      {source === 'error' && <div className="inline-alert error"><FileText size={16} />无法读取组长后端的运行记录，请确认 API 服务已启动。</div>}
      <div className="history-table-wrap"><table><thead><tr><th>分析名称</th><th>上传时间</th><th>数据集</th><th>状态</th><th>分析进度</th><th>分析结果</th><th /></tr></thead><tbody>{filtered.map(item => {
        return <tr key={item.id}><td><strong>{item.name}</strong></td><td>{item.date}</td><td className="mono">{item.dataset}</td><td><span className={`table-status ${item.status}`}>{statusLabel(item.status)}</span></td><td>{userStage(item.detail)}</td><td>{item.detail.artifacts.length} 个结果</td><td><button className="table-action" onClick={() => setSelected(item)} aria-label={`查看 ${item.name}`}><ArrowUpRight size={16} /></button></td></tr>
      })}</tbody></table>{source !== 'loading' && filtered.length === 0 && <div className="table-empty">没有符合当前筛选条件的真实运行记录。</div>}</div>
    </section>
    {selected && <div className="drawer-backdrop" onMouseDown={event => event.target === event.currentTarget && setSelected(null)}><aside className="history-drawer" role="dialog" aria-modal="true" aria-labelledby="history-detail-title"><header><div><span className="eyebrow">Analysis Record</span><h2 id="history-detail-title">分析详情</h2></div><button className="icon-button" onClick={() => setSelected(null)} aria-label="关闭"><X size={17} /></button></header><div className="drawer-body"><div><span>分析名称</span><strong>{selected.name}</strong></div><div><span>数据集</span><strong className="mono">{selected.detail.files.map(file => file.original_name).join('、') || '尚未上传'}</strong></div><div><span>状态</span><strong>{statusLabel(selected.status)}</strong></div><div><span>分析进度</span><strong>{userStage(selected.detail)}</strong></div><div><span>分析产物</span><strong>{selected.detail.artifacts.length ? selected.detail.artifacts.map(artifact => <a key={artifact.artifact_id} href={artifactDownloadUrl(selected.id, artifact.artifact_id)}>{artifact.relative_path.split('/').pop()}</a>) : '尚未生成结果'}</strong></div><div><span>分析说明</span><strong>{selected.detail.run.final_response ?? selected.detail.run.error ?? '分析仍在后台进行。'}</strong></div></div><div className="run-action-row">{selectedEegFile && <button className="button primary-button" onClick={() => navigate(`/analysis?run_id=${encodeURIComponent(selected.id)}&file_id=${encodeURIComponent(selectedEegFile.file_id)}`)}><BarChart3 size={16} />查看分析</button>}<button className="button secondary-button" onClick={() => navigate(`/report?run_id=${encodeURIComponent(selected.id)}`)}><FileText size={16} />查看报告</button></div><p className="honest-note">以上状态与结果均直接来自后端分析记录。</p></aside></div>}
  </div>
}

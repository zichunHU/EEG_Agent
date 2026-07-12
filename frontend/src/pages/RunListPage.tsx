import { RefreshCw } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { listRuns, RunRecord, statusBadgeClass, statusLabel } from '../api'

export default function RunListPage() {
  const [runs, setRuns] = useState<RunRecord[]>([])
  const [loading, setLoading] = useState(true)
  const refresh = useCallback(async () => { setLoading(true); try { setRuns(await listRuns()) } finally { setLoading(false) } }, [])
  useEffect(() => { void refresh() }, [refresh])
  return <div>
    <div className="page-header header-row"><div><h2>Run 列表</h2><p>SQLite 中持久化的本机分析 Run</p></div>
      <button className="btn btn-secondary" onClick={() => void refresh()}><RefreshCw size={14} />刷新</button></div>
    {loading ? <div className="card">加载中…</div> : runs.length === 0 ? <div className="card empty-state">暂无 Run</div> :
      <div className="card table-wrap"><table><thead><tr><th>目标</th><th>状态</th><th>轮次</th><th>更新时间</th><th /></tr></thead>
      <tbody>{runs.map(run => <tr key={run.run_id}><td><strong>{run.goal.goal}</strong><small>{run.run_id}</small></td>
        <td><span className={`badge ${statusBadgeClass(run.status)}`}>{statusLabel(run.status)}</span></td>
        <td>{run.turn_count}/{run.max_turns}</td><td>{new Date(run.updated_at).toLocaleString('zh-CN')}</td>
        <td><Link className="btn btn-sm btn-secondary" to={`/runs/${run.run_id}`}>查看</Link></td></tr>)}</tbody></table></div>}
  </div>
}

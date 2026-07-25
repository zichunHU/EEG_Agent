import { ArrowUpRight, RefreshCw } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { listRuns, RunRecord, statusLabel } from '../api'
import PageHeader from '../components/PageHeader'

export default function RunListPage() {
  const [runs, setRuns] = useState<RunRecord[]>([])
  const [loading, setLoading] = useState(true)

  const refresh = useCallback(async () => {
    setLoading(true)
    try {
      setRuns(await listRuns())
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { void refresh() }, [refresh])

  return <div>
    <PageHeader
      eyebrow="Agent Runs"
      title="Run 列表"
      description="查看已创建的本地分析 Run、执行状态、Planner 轮次和最终产物。"
      action={<button className="button secondary-button" onClick={() => void refresh()}><RefreshCw size={15} />刷新</button>}
    />
    <section className="card history-panel">
      <div className="history-table-wrap">
        <table>
          <thead><tr><th>目标</th><th>状态</th><th>轮次</th><th>更新时间</th><th /></tr></thead>
          <tbody>{runs.map(run => <tr key={run.run_id}>
            <td><strong>{run.goal.goal}</strong><small>{run.run_id}</small></td>
            <td><span className={`table-status ${run.status}`}>{statusLabel(run.status)}</span></td>
            <td>{run.turn_count}/{run.max_turns}</td>
            <td>{new Date(run.updated_at).toLocaleString('zh-CN')}</td>
            <td><Link className="table-action" to={`/runs/${run.run_id}`} aria-label={`查看 ${run.run_id}`}><ArrowUpRight size={16} /></Link></td>
          </tr>)}</tbody>
        </table>
        {loading && <div className="table-empty">正在加载 Run...</div>}
        {!loading && runs.length === 0 && <div className="table-empty">暂无 Run，请先创建一个 EEG 分析 Run。</div>}
      </div>
    </section>
  </div>
}

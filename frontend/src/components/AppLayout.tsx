import {
  BarChart3, BrainCircuit, Clock3, FileText, LayoutDashboard,
  Settings2, UploadCloud,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import { listModelProfiles } from '../api'
import { readCurrentRunId, subscribeCurrentRun } from '../currentRun'

const navigation = [
  { to: '/overview', label: '总览', icon: LayoutDashboard },
  { to: '/upload', label: '数据上传', icon: UploadCloud },
  { to: '/analysis', label: '分析工作台', icon: BarChart3 },
  { to: '/report', label: 'AI 报告', icon: FileText },
  { to: '/history', label: '历史记录', icon: Clock3 },
  { to: '/settings', label: '模型与能力', icon: Settings2 },
]

const pageMeta: Record<string, { eyebrow: string; title: string }> = {
  '/overview': { eyebrow: 'EEG Intelligence Platform', title: '科研分析总览' },
  '/upload': { eyebrow: 'Dataset Intake', title: '数据上传' },
  '/analysis': { eyebrow: 'Analysis Workspace', title: '分析工作台' },
  '/report': { eyebrow: 'AI Generated Report', title: 'AI 报告' },
  '/history': { eyebrow: 'Research Archive', title: '历史记录' },
  '/settings': { eyebrow: 'Workspace Settings', title: '模型与项目能力' },
}

export default function AppLayout() {
  const location = useLocation()
  const navigate = useNavigate()
  const queryRunId = new URLSearchParams(location.search).get('run_id')
  const [storedRunId, setStoredRunId] = useState(readCurrentRunId)
  const activeRunId = queryRunId ?? storedRunId
  const contextualPath = (path: string) => {
    if (!activeRunId || !['/analysis', '/report'].includes(path)) return path
    return `${path}?run_id=${encodeURIComponent(activeRunId)}`
  }
  const current = pageMeta[location.pathname] ?? pageMeta['/overview']
  const [runtime, setRuntime] = useState<'checking' | 'online' | 'offline'>('checking')
  const [provider, setProvider] = useState('')

  useEffect(() => subscribeCurrentRun(() => setStoredRunId(readCurrentRunId())), [])

  useEffect(() => {
    let active = true
    void listModelProfiles()
      .then(catalog => {
        if (!active) return
        setProvider(catalog.runtime.provider === 'mock' ? 'Mock 模型' : catalog.runtime.model)
        setRuntime('online')
      })
      .catch(() => {
        if (active) setRuntime('offline')
      })
    return () => { active = false }
  }, [])

  return <div className="app-shell">
    <aside className="sidebar" data-od-id="sidebar-navigation">
      <div className="brand-lockup">
        <span className="brand-mark"><BrainCircuit size={19} /></span>
        <div><strong>EEG Agent</strong><small>Intelligence Platform</small></div>
      </div>
      <div className="nav-label">工作空间</div>
      <nav className="sidebar-nav">{navigation.map(item => <NavLink
        key={item.to}
        to={contextualPath(item.to)}
        end={item.to === '/runs'}
        className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
        data-od-id={`nav-${item.to.slice(1).replace('/', '-')}`}
      ><item.icon size={17} /><span>{item.label}</span></NavLink>)}</nav>
      <div className="runtime-card" data-od-id="runtime-status">
        <div><strong>Agent Runtime</strong><span className="status-dot" /></div>
        <p>{runtime === 'checking' ? '正在连接组长后端…' : runtime === 'online' ? `后端服务已连接\n${provider}` : '后端服务未连接\n请启动 API 服务'}</p>
      </div>
    </aside>

    <div className="main-shell">
      <header className="topbar" data-od-id="top-header">
        <div className="topbar-title">
          <span className="mobile-brand"><BrainCircuit size={17} /></span>
          <div><small>{current.eyebrow}</small><strong>{current.title}</strong></div>
        </div>
        <div className="topbar-actions">
          <span className={`system-pill ${runtime === 'online' ? '' : 'status-pill neutral'}`}><span className="status-dot" />{runtime === 'checking' ? '连接中' : runtime === 'online' ? '系统在线' : '后端离线'}</span>
          <button className="icon-button" onClick={() => navigate('/settings')} aria-label="设置"><Settings2 size={17} /></button>
          <button className="user-button"><span>Q</span><strong>研究工作区</strong></button>
        </div>
      </header>
      <main className="page-content"><Outlet /></main>
    </div>

    <nav className="bottom-nav" aria-label="移动端主导航">{navigation.map(item => <NavLink
      key={item.to}
      to={contextualPath(item.to)}
      end={item.to === '/runs'}
      className={({ isActive }) => `bottom-nav-item ${isActive ? 'active' : ''}`}
    ><item.icon size={17} /><span>{item.label}</span></NavLink>)}</nav>
  </div>
}

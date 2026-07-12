import { BrainCircuit, List, Play, Settings2 } from 'lucide-react'
import { Navigate, NavLink, Route, Routes } from 'react-router-dom'
import RunCreatePage from './pages/RunCreatePage'
import RunDetailPage from './pages/RunDetailPage'
import RunListPage from './pages/RunListPage'
import ToolsPage from './pages/ToolsPage'

const navItems = [
  { to: '/runs/new', icon: Play, label: '创建 Run' },
  { to: '/runs', icon: List, label: 'Run 列表' },
  { to: '/capabilities', icon: Settings2, label: '模型与能力' },
]

export default function App() {
  return <div className="app-layout">
    <aside className="sidebar">
      <div className="sidebar-logo">
        <h1><span className="brand-mark"><BrainCircuit size={20} /></span><span>EEG Agent</span></h1>
        <p>Auditable analysis workspace</p>
      </div>
      <nav className="sidebar-nav">{navItems.map(item => <NavLink
        key={item.to} to={item.to}
        className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
      ><item.icon size={18} /><span>{item.label}</span></NavLink>)}</nav>
    </aside>
    <main className="main-content"><Routes>
      <Route path="/" element={<Navigate to="/runs/new" replace />} />
      <Route path="/runs/new" element={<RunCreatePage />} />
      <Route path="/runs" element={<RunListPage />} />
      <Route path="/runs/:runId" element={<RunDetailPage />} />
      <Route path="/capabilities" element={<ToolsPage />} />
    </Routes></main>
  </div>
}

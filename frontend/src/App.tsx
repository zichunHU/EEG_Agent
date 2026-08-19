import { Navigate, Route, Routes } from 'react-router-dom'
import AppLayout from './components/AppLayout'
import AnalysisPage from './pages/AnalysisPage'
import HistoryPage from './pages/HistoryPage'
import OverviewPage from './pages/OverviewPage'
import ReportPage from './pages/ReportPage'
import ToolsPage from './pages/ToolsPage'
import UploadPage from './pages/UploadPage'
import RunWorkspacePage from './pages/RunWorkspacePage'

export default function App() {
  return <Routes>
    <Route element={<AppLayout />}>
      <Route index element={<Navigate to="/overview" replace />} />
      <Route path="/overview" element={<OverviewPage />} />
      <Route path="/upload" element={<UploadPage />} />
      <Route path="/analysis" element={<AnalysisPage />} />
      <Route path="/report" element={<ReportPage />} />
      <Route path="/history" element={<HistoryPage />} />
      <Route path="/settings" element={<ToolsPage />} />
      <Route path="/runs/new" element={<Navigate to="/upload" replace />} />
      <Route path="/runs" element={<Navigate to="/history" replace />} />
      <Route path="/runs/:runId" element={<RunWorkspacePage />} />
      <Route path="*" element={<Navigate to="/overview" replace />} />
    </Route>
  </Routes>
}

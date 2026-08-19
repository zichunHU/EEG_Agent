import {
  ArrowRight, BarChart3, BrainCircuit, CheckCircle2, Database,
  FileCheck2, FileText, ScanSearch, Sparkles, UploadCloud,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { getRun, listRuns, RunDetail } from '../api'
import PageHeader from '../components/PageHeader'

const capabilities = [
  { icon: Database, title: '数据接入', copy: '统一接入 EDF、SET、MAT 等常见 EEG 数据格式，并保存数据集上下文。' },
  { icon: FileCheck2, title: '预处理与伪迹去除', copy: '组织滤波、重参考、坏导处理与 ICA 流程，参数和步骤持续留痕。' },
  { icon: ScanSearch, title: 'ERP / 时域分析', copy: '围绕事件、Epoch 与关键成分建立可验证的波形分析过程。' },
  { icon: Sparkles, title: 'AI 协同解读', copy: 'Agent 汇总处理证据与关键发现，辅助研究者形成可核查判断。' },
  { icon: FileText, title: '报告与历史留档', copy: '把分析步骤、结果与解释组织为报告，并保留完整科研追溯链。' },
]

const workflow = [
  ['01', '上传数据', '校验格式与数据集信息'],
  ['02', '处理与清洗', '配置参数并记录处理日志'],
  ['03', '分析与验证', '检查信号与 ERP 关键成分'],
  ['04', '输出报告', '生成结论并保存历史版本'],
]

export default function OverviewPage() {
  const [details, setDetails] = useState<RunDetail[]>([])
  const [runtime, setRuntime] = useState<'loading' | 'online' | 'offline'>('loading')

  useEffect(() => {
    let active = true
    void listRuns()
      .then(runs => Promise.all(runs.map(run => getRun(run.run_id))))
      .then(records => {
        if (!active) return
        setDetails(records)
        setRuntime('online')
      })
      .catch(() => {
        if (active) setRuntime('offline')
      })
    return () => { active = false }
  }, [])

  const eegFiles = details.flatMap(detail => detail.files).filter(file =>
    /\.(cnt|edf|set|mat|vhdr)$/i.test(file.original_name),
  )
  const reports = details.filter(detail =>
    Boolean(detail.run.final_response)
    || detail.artifacts.some(artifact => artifact.relative_path.toLowerCase().endsWith('.md')),
  ).length

  return <div>
    <PageHeader eyebrow="Overview" title="把脑电数据，转化为可验证的科研结论。" description="从 EEG 数据导入、预处理、信号分析、ERP 检测到 AI 报告生成，形成可追溯、可验证、可协同的一体化分析闭环。" action={<Link className="button primary-button" to="/upload"><UploadCloud size={16} />上传数据</Link>} />

    <section className="intro-panel card" data-od-id="platform-introduction">
      <div><span className="eyebrow">What is EEG Agent</span><h2>面向脑电研究流程的 AI 分析协作者</h2><p>EEG Agent 不是替代研究者判断的自动诊断工具。它把分散的数据处理、参数记录、信号检查与报告撰写连接成一条透明工作流，让每一个结论都能回到对应的数据、工具和处理步骤。</p></div>
      <div className="principle-list">{[['可追溯', '数据、参数与产物完整留档'], ['可验证', '分析结论对应可检查的证据'], ['可协同', 'Agent 与研究者共享同一工作上下文']].map(([title, copy]) => <div key={title}><CheckCircle2 size={17} /><span><strong>{title}</strong><small>{copy}</small></span></div>)}</div>
    </section>

    <section className="section-block" data-od-id="core-capabilities">
      <div className="section-heading"><div><span className="eyebrow">Core Capabilities</span><h2>一条工作流，连接完整实验上下文</h2></div></div>
      <div className="capability-grid">{capabilities.map(item => <article className="card capability-card" key={item.title}><span className="icon-tile"><item.icon size={18} /></span><h3>{item.title}</h3><p>{item.copy}</p></article>)}</div>
    </section>

    <section className="section-block" data-od-id="workflow-overview">
      <div className="section-heading"><div><span className="eyebrow">Research Workflow</span><h2>从原始数据到可复现报告</h2></div><span className="section-note">四个阶段 · 全程留痕</span></div>
      <div className="workflow-grid">{workflow.map(([number, title, copy], index) => <article className="workflow-step" key={title}><span className="step-number mono">{number}</span><div><h3>{title}</h3><p>{copy}</p></div>{index < workflow.length - 1 && <ArrowRight className="workflow-arrow" size={17} />}</article>)}</div>
    </section>

    <div className="overview-bottom-grid">
      <section className="card status-overview" data-od-id="system-status-overview"><div className="section-heading"><div><span className="eyebrow">System Status</span><h2>系统状态</h2></div><span className={`status-pill ${runtime === 'online' ? '' : 'neutral'}`}><span className="status-dot" />{runtime === 'loading' ? '正在同步' : runtime === 'online' ? 'Runtime 就绪' : '后端离线'}</span></div><div className="status-stat-grid">{[['分析任务', String(details.length)], ['已上传数据集', String(eegFiles.length)], ['已生成报告', String(reports)]].map(([label, value]) => <div key={label}><strong className="mono">{runtime === 'loading' ? '—' : value}</strong><span>{label}</span></div>)}</div><p className="honest-note">{runtime === 'offline' ? '无法连接组长后端，请确认 API 服务已启动。' : '统计直接来自组长后端的 Run、上传文件和报告产物记录。'}</p></section>
      <section className="card quick-actions" data-od-id="quick-actions"><div><span className="eyebrow">Quick Access</span><h2>快速开始</h2></div><div className="quick-link-list"><Link to="/upload"><UploadCloud size={17} /><span><strong>上传 EEG 数据</strong><small>创建新的分析记录</small></span><ArrowRight size={15} /></Link><Link to="/analysis"><BarChart3 size={17} /><span><strong>进入分析工作台</strong><small>配置处理与检查信号</small></span><ArrowRight size={15} /></Link><Link to="/report"><BrainCircuit size={17} /><span><strong>查看 AI 报告</strong><small>生成与导出研究摘要</small></span><ArrowRight size={15} /></Link></div></section>
    </div>
  </div>
}

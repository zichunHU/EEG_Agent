import {
  Activity, CheckCircle2, FileSearch, KeyRound, RefreshCw, Save, Server,
  Settings2, ShieldCheck, SlidersHorizontal, Sparkles,
} from 'lucide-react'
import { FormEvent, useCallback, useEffect, useMemo, useState } from 'react'
import {
  Capability, configureModel, listCapabilities, listSkills, listTools, matlabStatus,
  modelStatus, RuntimeModelStatus, SkillSpec, ToolSpec,
} from '../api'
import PageHeader from '../components/PageHeader'

type CapabilityState = Capability['status']

const capabilityCards = [
  {
    capability: 'matlab_eeglab_inspection',
    tool: 'inspect_eeg_dataset',
    icon: FileSearch,
    title: 'EEG 数据检查',
    description: '读取 EEG 文件结构、通道、采样率、事件与导入警告，原始文件保持只读。',
  },
  {
    capability: 'matlab_eeglab_continuous_preprocessing',
    tool: 'preprocess_continuous_eeg',
    icon: Settings2,
    title: 'EEGLAB 连续预处理',
    description: '通过受控 MATLAB / EEGLAB 流程创建可追溯的连续 EEG 派生数据与质量控制结果。',
  },
  {
    capability: 'event_related_potential_analysis',
    tool: 'analyze_erp',
    icon: Activity,
    title: 'ERP 分析',
    description: '根据真实事件标记进行 epoch、基线校正、事件锁定平均和描述性峰值检测。',
  },
] as const

const toolCopy: Record<string, { title: string; description: string }> = {
  list_workspace: { title: '分析文件清单', description: '查看本次分析已上传的数据和已生成的结果。' },
  read_file: { title: '读取文本材料', description: '在当前分析范围内读取可审计的文本或表格内容。' },
  write_artifact: { title: '保存分析产物', description: '把受控流程得到的结果写入本次分析的可下载产物。' },
  write_markdown_report: { title: '生成结构化报告', description: '基于真实工具结果生成可追溯的 Markdown 报告。' },
  parse_result_table: { title: '统计结果整理', description: '读取已有统计表并保留原始证据，不补造缺失数值。' },
  inspect_eeg_dataset: { title: 'MATLAB / EEGLAB 数据检查', description: '检查 SET 或 BrainVision 数据集的结构、通道与事件信息。' },
  preprocess_continuous_eeg: { title: 'MATLAB / EEGLAB 连续预处理', description: '执行固定、可追溯的连续 EEG 预处理配置。' },
  analyze_erp: { title: '事件相关电位分析', description: '从真实事件标记生成 ERP 结果、波形图与执行报告。' },
}

const skillCopy: Record<string, { title: string; description: string }> = {
  'eeglab-dataset-inspection': { title: 'EEGLAB 数据集检查', description: '指导对 EEG 数据格式、通道、事件和导入状态进行只读检查。' },
  'eeglab-continuous-preprocessing': { title: '连续 EEG 预处理', description: '定义受控的连续数据预处理范围、参数边界和派生产物要求。' },
  'erp-analysis': { title: 'ERP 分析', description: '仅在真实事件可用时执行 epoch、基线校正、平均和峰值检测。' },
  'evidence-bounded-interpretation': { title: '证据边界解释', description: '要求所有解释严格基于已观察到的结果，不虚构统计或脑区结论。' },
  'input-triage': { title: '材料识别与整理', description: '识别 EEG 数据、统计结果表和文本证据的适用处理路径。' },
  'markdown-report-authoring': { title: '结构化报告生成', description: '将真实工具观察整理为可下载、可追溯的 Markdown 报告。' },
}

function stateLabel(state: CapabilityState | undefined) {
  if (state === 'available') return '可用'
  if (state === 'unconfigured') return '待配置'
  return '暂不可用'
}

function friendlyToolName(name: string) {
  return toolCopy[name]?.title ?? '受控分析工具'
}

export default function ToolsPage() {
  const [tools, setTools] = useState<ToolSpec[]>([])
  const [skills, setSkills] = useState<SkillSpec[]>([])
  const [capabilities, setCapabilities] = useState<Capability[]>([])
  const [model, setModel] = useState<RuntimeModelStatus | null>(null)
  const [matlab, setMatlab] = useState<Record<string, unknown>>({})
  const [baseUrl, setBaseUrl] = useState('https://api.deepseek.com')
  const [modelName, setModelName] = useState('deepseek-v4-pro')
  const [apiKey, setApiKey] = useState('')
  const [temperature, setTemperature] = useState(0.2)
  const [maxTokens, setMaxTokens] = useState(8000)
  const [timeoutSeconds, setTimeoutSeconds] = useState(60)
  const [retries, setRetries] = useState(3)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  const load = useCallback(async () => {
    try {
      const [nextTools, nextSkills, nextCapabilities, nextModel, nextMatlab] = await Promise.all([
        listTools(), listSkills(), listCapabilities(), modelStatus(), matlabStatus(),
      ])
      setTools(nextTools)
      setSkills(nextSkills)
      setCapabilities(nextCapabilities)
      setModel(nextModel)
      setMatlab(nextMatlab)
      if (nextModel.provider === 'deepseek') {
        setBaseUrl(nextModel.base_url ?? '')
        setModelName(nextModel.model)
        setTemperature(nextModel.temperature ?? 0.2)
        setMaxTokens(nextModel.max_tokens ?? 8000)
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : '系统状态加载失败')
    }
  }, [])

  useEffect(() => { void load() }, [load])

  const capabilityByName = useMemo(
    () => new Map(capabilities.map(item => [item.name, item])),
    [capabilities],
  )

  const save = async (event: FormEvent) => {
    event.preventDefault()
    setBusy(true)
    setError('')
    setMessage('')
    try {
      const next = await configureModel({
        provider: 'deepseek',
        base_url: baseUrl.trim(),
        model: modelName.trim(),
        temperature,
        max_tokens: maxTokens,
        timeout_seconds: timeoutSeconds,
        retries,
        ...(apiKey ? { api_key: apiKey } : {}),
      })
      setModel(next)
      setApiKey('')
      if (!next.configured) throw new Error('未检测到 API Key。请填写 DEEPSEEK_API_KEY 后重新保存。')
      setMessage('DeepSeek 配置已更新；新的 Planner 与报告生成将使用此设置。')
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : '模型配置失败')
    } finally {
      setBusy(false)
    }
  }

  const connected = model?.provider === 'deepseek' && model.configured
  const inspection = capabilityByName.get('matlab_eeglab_inspection')
  const preprocessing = capabilityByName.get('matlab_eeglab_continuous_preprocessing')

  return <div className="capabilities-page">
    <PageHeader
      eyebrow="Workspace Settings"
      title="模型与项目能力"
      description="查看当前 DeepSeek 连接和 EEG Agent 可执行的真实分析能力。"
      action={<button className="button secondary-button" type="button" onClick={() => void load()} disabled={busy}>
        <RefreshCw className={busy ? 'spin' : ''} size={15} />刷新状态
      </button>}
    />

    <section className="model-connection-card" data-od-id="model-connection">
      <div className="model-connection-copy">
        <span className="icon-tile inverse"><Sparkles size={20} /></span>
        <div><span className="eyebrow">Model connection</span><h2>DeepSeek V4 Pro</h2>
          <p>Planner 与基于真实 Artifact 的报告生成均使用当前 DeepSeek 连接。</p></div>
      </div>
      <div className={`model-status-pill ${connected ? 'connected' : 'warning'}`}>
        <span className="status-dot" />{connected ? '已连接' : '需要配置'}
      </div>
      <div className="model-connection-grid">
        <div><span>Provider</span><strong>DeepSeek</strong></div>
        <div><span>Model</span><strong>{model?.model ?? '正在读取'}</strong></div>
        <div><span>API 状态</span><strong>{connected ? '密钥已安全加载' : '未检测到可用密钥'}</strong></div>
      </div>
    </section>

    <details className="card model-advanced-card">
      <summary><span><SlidersHorizontal size={17} /><strong>调整模型连接与生成参数</strong><small>API Key 不会通过接口回显；留空将保留当前已加载的 Key。</small></span></summary>
      <form className="model-config-form" onSubmit={save}>
        <label><span>API Base URL</span><div className="input-with-icon"><Server size={16} /><input className="form-input" type="url" required value={baseUrl} onChange={event => setBaseUrl(event.target.value)} /></div></label>
        <label><span>模型名称</span><input className="form-input" list="deepseek-models" required value={modelName} onChange={event => setModelName(event.target.value)} />
          <datalist id="deepseek-models"><option value="deepseek-v4-pro" /><option value="deepseek-v4-flash" /></datalist></label>
        <label><span>API Key</span><div className="input-with-icon"><KeyRound size={16} /><input className="form-input" type="password" value={apiKey} onChange={event => setApiKey(event.target.value)} autoComplete="new-password" placeholder={model?.has_api_key ? '已配置；留空保留当前 Key' : '请输入 DeepSeek API Key'} /></div></label>
        <label><span>Temperature</span><input className="form-input" type="number" min="0" max="2" step="0.1" value={temperature} onChange={event => setTemperature(Number(event.target.value))} /></label>
        <label><span>Max tokens</span><input className="form-input" type="number" min="1" max="384000" value={maxTokens} onChange={event => setMaxTokens(Number(event.target.value))} /></label>
        <label><span>请求超时（秒）</span><input className="form-input" type="number" min="1" value={timeoutSeconds} onChange={event => setTimeoutSeconds(Number(event.target.value))} /></label>
        <label><span>失败重试次数</span><input className="form-input" type="number" min="1" max="10" value={retries} onChange={event => setRetries(Number(event.target.value))} /></label>
        <div className="model-config-action"><button className="button primary-button" disabled={busy} type="submit"><Save size={16} />{busy ? '正在保存…' : '保存配置'}</button></div>
      </form>
      {error && <div className="inline-message error">{error}</div>}
      {message && <div className="inline-message success"><CheckCircle2 size={15} />{message}</div>}
    </details>

    <section className="capability-section">
      <div className="section-heading"><div><span className="eyebrow">Agent capabilities</span><h2>Agent 能力</h2><p>仅列出当前后端已注册的真实处理能力。</p></div></div>
      <div className="agent-capability-grid">{capabilityCards.map(item => {
        const state = capabilityByName.get(item.capability)?.status
        const Icon = item.icon
        return <article className="card agent-capability-card" key={item.capability}>
          <div className="capability-card-top"><span className="icon-tile"><Icon size={19} /></span><span className={`badge capability-${state ?? 'unavailable'}`}>{stateLabel(state)}</span></div>
          <h3>{item.title}</h3><p>{item.description}</p>
          <small>{tools.some(tool => tool.name === item.tool) ? '已注册受控工具' : '工具尚未注册'}</small>
        </article>
      })}</div>
    </section>

    <section className="capability-section">
      <div className="section-heading"><div><span className="eyebrow">Available tools</span><h2>Tool 能力</h2><p>工具由 Agent 在已激活 Skill 与权限策略约束下调用。</p></div></div>
      <div className="tool-card-grid">{tools.map(tool => {
        const capability = tool.name === 'inspect_eeg_dataset' ? inspection : tool.name === 'preprocess_continuous_eeg' ? preprocessing : undefined
        const state = capability?.status ?? 'available'
        const copy = toolCopy[tool.name] ?? { title: '受控分析工具', description: tool.description }
        return <article className="card tool-capability-card" key={tool.name}>
          <div className="capability-card-top"><h3>{copy.title}</h3><span className={`badge capability-${state}`}>{stateLabel(state)}</span></div>
          <p>{copy.description}</p>
          <small>{tool.required_skill ? `需先启用：${skillCopy[tool.required_skill]?.title ?? '相关分析能力'}` : '可由基础工作流调用'}</small>
        </article>
      })}</div>
    </section>

    <section className="capability-section">
      <div className="section-heading"><div><span className="eyebrow">Project skills</span><h2>Skill 能力</h2><p>每项 Skill 都限定了可调用的受控工具与分析边界。</p></div></div>
      <div className="skill-card-grid">{skills.map(skill => {
        const copy = skillCopy[skill.name] ?? { title: '项目分析能力', description: skill.description }
        return <article className="card skill-capability-card" key={skill.name}>
          <span className="icon-tile"><ShieldCheck size={18} /></span><h3>{copy.title}</h3><p>{copy.description}</p>
          <div><span>关联工具</span><strong>{skill.allowed_tools.map(friendlyToolName).join('、') || '无'}</strong></div>
        </article>
      })}</div>
    </section>

    <section className="card environment-card">
      <div><span className="icon-tile"><CheckCircle2 size={18} /></span><span><strong>本地分析环境</strong><small>数据检查：{stateLabel(inspection?.status)} · 连续预处理：{stateLabel(preprocessing?.status)} · MATLAB 配置：{Boolean(matlab.configured) ? '已就绪' : '待配置'}</small></span></div>
      <p>路径与底层变量不会显示在此页面；具体错误会在分析任务失败时以用户可读的方式提示。</p>
    </section>
  </div>
}

import {
  Activity, CheckCircle2, FileSearch, KeyRound, Pencil, Play, Plus, RefreshCw,
  Save, Server, Settings2, ShieldCheck, Sparkles, Trash2, Wifi, X,
} from 'lucide-react'
import { FormEvent, useCallback, useEffect, useMemo, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  activateModelProfile, Capability, createModelProfile, deleteModelProfile,
  fetchProfileModels, getRagStatus, getSkill, listCapabilities, listModelProfiles, listSkills, listTools,
  matlabStatus, ModelProfile, ModelProfileCatalog, ModelProfileWrite, RagStatus, setRagEnabled,
  SkillDetail, SkillSpec, testModelProfile, ToolSpec, updateModelProfile,
} from '../api'
import PageHeader from '../components/PageHeader'

type CapabilityState = Capability['status']

const capabilityCards = [
  {
    capability: 'matlab_eeglab_inspection',
    tool: 'inspect_eeg_bundle',
    icon: FileSearch,
    title: 'EEG 数据检查',
    description: '读取 EEG 文件结构、通道、采样率、事件与导入警告，原始文件保持只读。',
  },
  {
    capability: 'matlab_eeglab_continuous_preprocessing',
    tool: 'apply_continuous_preprocessing',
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
  inspect_eeg_bundle: { title: 'EEG 数据包检查', description: '检查 SET/FDT 或 BrainVision 数据包、事件、参考和坐标。' },
  recommend_analysis_config: { title: '数据驱动推荐配置', description: '按实验说明和数据证据给出依据、置信度及备选项。' },
  apply_continuous_preprocessing: { title: '连续预处理门禁', description: '仅在推荐配置获批且哈希未过期时执行。' },
  fit_ica: { title: '拟合 ICA', description: '在独立 ICA 带宽副本上按实际秩拟合分解。' },
  apply_ica_decision: { title: '应用 ICA 决定', description: '仅剔除用户确认的候选成分。' },
  propose_epochs: { title: 'Epoch 方案', description: '根据已确认事件语义提出分段与基线方案。' },
  apply_epoch_decision: { title: '应用 Epoch 决定', description: '仅剔除用户确认的坏 epoch 候选。' },
  analyze_tfr: { title: '时频分析', description: '生成 ERSP、ITC 和频段摘要。' },
  render_eeg_window: { title: 'EEG 窗口视觉证据', description: '只渲染必要通道和时间窗，不传完整二进制。' },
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

const emptyForm: ModelProfileWrite = {
  name: '',
  base_url: 'http://127.0.0.1:11434/v1',
  model: '',
  temperature: 0.2,
  max_tokens: 8000,
  timeout_seconds: 60,
  retries: 3,
  input_modalities: ['text'],
}

function stateLabel(state: CapabilityState | undefined) {
  if (state === 'available') return '可用'
  if (state === 'unconfigured') return '待配置'
  return '暂不可用'
}

function friendlyToolName(name: string) {
  return toolCopy[name]?.title ?? '受控分析工具'
}

function schemaFields(schema: Record<string, unknown>) {
  const properties = schema.properties
  if (!properties || typeof properties !== 'object') return []
  return Object.entries(properties as Record<string, Record<string, unknown>>).map(([name, field]) => ({
    name,
    type: String(field.type ?? field.title ?? 'any'),
    description: String(field.description ?? '未提供字段说明'),
  }))
}

export default function ToolsPage() {
  const [tools, setTools] = useState<ToolSpec[]>([])
  const [skills, setSkills] = useState<SkillSpec[]>([])
  const [capabilities, setCapabilities] = useState<Capability[]>([])
  const [catalog, setCatalog] = useState<ModelProfileCatalog | null>(null)
  const [matlab, setMatlab] = useState<Record<string, unknown>>({})
  const [ragStatus, setRagStatus] = useState<RagStatus | null>(null)
  const [editing, setEditing] = useState<ModelProfile | 'new' | null>(null)
  const [form, setForm] = useState<ModelProfileWrite>(emptyForm)
  const [apiKey, setApiKey] = useState('')
  const [clearKey, setClearKey] = useState(false)
  const [modelOptions, setModelOptions] = useState<string[]>([])
  const [busy, setBusy] = useState('')
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [selectedTool, setSelectedTool] = useState<ToolSpec | null>(null)
  const [selectedSkill, setSelectedSkill] = useState<SkillDetail | null>(null)
  const [detailBusy, setDetailBusy] = useState(false)

  const load = useCallback(async () => {
    setError('')
    try {
      const [nextTools, nextSkills, nextCapabilities, nextCatalog, nextMatlab, nextRag] = await Promise.all([
        listTools(), listSkills(), listCapabilities(), listModelProfiles(), matlabStatus(), getRagStatus(),
      ])
      setTools(nextTools)
      setSkills(nextSkills)
      setCapabilities(nextCapabilities)
      setCatalog(nextCatalog)
      setMatlab(nextMatlab)
      setRagStatus(nextRag)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : '系统状态加载失败')
    }
  }, [])

  useEffect(() => { void load() }, [load])

  const capabilityByName = useMemo(
    () => new Map(capabilities.map(item => [item.name, item])),
    [capabilities],
  )
  const runtime = catalog?.runtime
  const activeProfile = catalog?.profiles.find(profile => profile.profile_id === catalog.active_profile_id)
  const inspection = capabilityByName.get('matlab_eeglab_inspection')
  const preprocessing = capabilityByName.get('matlab_eeglab_continuous_preprocessing')

  const openNew = () => {
    setEditing('new')
    setForm({ ...emptyForm })
    setApiKey('')
    setClearKey(false)
    setModelOptions([])
    setError('')
    setMessage('')
  }

  const openEdit = (profile: ModelProfile) => {
    setEditing(profile)
    setForm({
      name: profile.name,
      base_url: profile.base_url,
      model: profile.model,
      temperature: profile.temperature,
      max_tokens: profile.max_tokens,
      timeout_seconds: profile.timeout_seconds,
      retries: profile.retries,
      input_modalities: profile.input_modalities,
    })
    setApiKey('')
    setClearKey(false)
    setModelOptions([])
    setError('')
    setMessage('')
  }

  const saveProfile = async (event: FormEvent) => {
    event.preventDefault()
    setBusy('save')
    setError('')
    setMessage('')
    try {
      const payload: ModelProfileWrite = {
        ...form,
        ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}),
        ...(editing !== 'new' && clearKey ? { api_key: null } : {}),
      }
      if (editing === 'new') await createModelProfile(payload)
      else if (editing) await updateModelProfile(editing.profile_id, payload)
      await load()
      setEditing(null)
      setMessage(editing === 'new' ? '模型配置已保存，可在列表中测试并激活。' : '模型配置已更新。')
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : '模型配置保存失败')
    } finally {
      setBusy('')
    }
  }

  const activate = async (profileId: string | null) => {
    setBusy(`activate:${profileId ?? 'mock'}`)
    setError('')
    setMessage('')
    try {
      const next = await activateModelProfile(profileId)
      setCatalog(next)
      setMessage(profileId ? '已切换活跃模型配置。' : '已切换到本地 Mock 模型。')
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : '切换模型失败')
    } finally {
      setBusy('')
    }
  }

  const test = async (profile: ModelProfile) => {
    setBusy(`test:${profile.profile_id}`)
    setError('')
    setMessage('')
    try {
      const result = await testModelProfile(profile.profile_id)
      await load()
      setMessage(
        result.vision_verified
          ? `连接成功：${result.model} · 已通过真实图片识别 · ${result.latency_ms} ms`
          : `连接成功：${result.model} · 文本验证 · ${result.latency_ms} ms`,
      )
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : '连接测试失败')
    } finally {
      setBusy('')
    }
  }

  const fetchModels = async (profile: ModelProfile) => {
    setBusy(`models:${profile.profile_id}`)
    setError('')
    setMessage('')
    try {
      const result = await fetchProfileModels(profile.profile_id)
      setModelOptions(result.models)
      openEdit(profile)
      setModelOptions(result.models)
      setMessage(`已获取 ${result.models.length} 个模型；仍可自由输入模型 ID。`)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : '获取模型列表失败')
    } finally {
      setBusy('')
    }
  }

  const remove = async (profile: ModelProfile) => {
    if (!globalThis.confirm(`永久删除模型配置“${profile.name}”？`)) return
    setBusy(`delete:${profile.profile_id}`)
    setError('')
    setMessage('')
    try {
      await deleteModelProfile(profile.profile_id)
      await load()
      setMessage('模型配置已删除。')
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : '删除模型配置失败')
    } finally {
      setBusy('')
    }
  }

  const toggleRag = async (enabled: boolean) => {
    setBusy('rag-toggle')
    setError('')
    setMessage('')
    try {
      const next = await setRagEnabled(enabled)
      setRagStatus(next)
      await load()
      setMessage(
        enabled
          ? 'RAG 已开启：文献 Skill、检索 Tool 与报告证据链已恢复运行。'
          : 'RAG 已关闭：Planner、Tool、Skill、诊断检索与报告 RAG 证据链均已屏蔽。',
      )
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'RAG 开关切换失败')
    } finally {
      setBusy('')
    }
  }

  const setField = <Key extends keyof ModelProfileWrite>(
    key: Key,
    value: ModelProfileWrite[Key],
  ) => setForm(current => ({ ...current, [key]: value }))

  const openSkill = async (skill: SkillSpec) => {
    setDetailBusy(true)
    setError('')
    try {
      setSelectedSkill(await getSkill(skill.name))
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Skill 详情加载失败')
    } finally {
      setDetailBusy(false)
    }
  }

  return <div className="capabilities-page">
    <PageHeader
      eyebrow="Workspace Settings"
      title="模型与项目能力"
      description="管理符合 OpenAI Chat Completions 协议的模型连接，并查看 EEG Agent 的受控分析能力。"
      action={<button className="button secondary-button" type="button" onClick={() => void load()} disabled={Boolean(busy)}><RefreshCw className={busy ? 'spin' : ''} size={15} />刷新状态</button>}
    />

    <section className="model-connection-card" data-od-id="model-connection">
      <div className="model-connection-copy"><span className="icon-tile inverse"><Sparkles size={20} /></span><div><span className="eyebrow">Active model</span><h2>{runtime?.provider === 'mock' ? '本地 Mock 模型' : activeProfile?.name ?? '正在读取配置'}</h2><p>{runtime?.provider === 'mock' ? '当前使用确定性的本地演示模型，不会发出外部 API 请求。' : 'Planner、Verifier 与报告生成将使用此 OpenAI-compatible Chat Completions 连接。'}</p></div></div>
      <div className={`model-status-pill ${runtime?.configured ? 'connected' : 'warning'}`}><span className="status-dot" />{runtime?.configured ? '运行时已就绪' : '需要配置'}</div>
      <div className="model-connection-grid"><div><span>Provider</span><strong>{runtime?.provider === 'openai_compatible' ? 'OpenAI compatible' : 'Mock'}</strong></div><div><span>Model</span><strong>{runtime?.model ?? '正在读取'}</strong></div><div><span>API Key</span><strong>{runtime?.provider === 'mock' ? '不需要' : runtime?.has_api_key ? '已保存到本地配置' : '无鉴权连接'}</strong></div></div>
    </section>

    <section className={`card rag-feature-card ${ragStatus?.enabled ? 'enabled' : 'disabled'}`} data-od-id="rag-feature-toggle">
      <div className="rag-feature-copy">
        <span className="icon-tile"><FileSearch size={19} /></span>
        <div>
          <span className="eyebrow">Retrieval augmented generation</span>
          <h2>RAG 文献证据功能</h2>
          <p>{ragStatus?.enabled ? '已允许 Agent 在分析完成后按需进入文献证据阶段。' : '已全局关闭；Agent 不会看到、激活或执行任何 RAG 文献能力。'}</p>
        </div>
      </div>
      <div className="rag-feature-state">
        <span className={`badge ${ragStatus?.enabled && ragStatus.ready ? 'badge-success' : ragStatus?.enabled ? 'badge-warning' : 'capability-unavailable'}`}>
          {ragStatus?.enabled ? (ragStatus.ready ? '已开启 · 就绪' : '已开启 · 服务未就绪') : '已关闭'}
        </span>
        <label className="rag-feature-switch" aria-label="RAG 功能开关">
          <input type="checkbox" checked={Boolean(ragStatus?.enabled)} disabled={!ragStatus || Boolean(busy)} onChange={event => void toggleRag(event.target.checked)} />
          <i aria-hidden="true" />
          <strong>{busy === 'rag-toggle' ? '切换中…' : ragStatus?.enabled ? '关闭 RAG' : '开启 RAG'}</strong>
        </label>
      </div>
      <p className="rag-feature-detail">{ragStatus?.detail ?? '正在读取 RAG 运行时状态…'} · transport={ragStatus?.transport ?? '—'}</p>
      <p className="rag-feature-note">关闭时后端会先切断运行时门控，再卸载 <code>rag_retrieve</code>/<code>verify_claim</code>、隐藏 <code>literature-evidence</code> Skill 并关闭 RAG 客户端；开启后才重新注册并允许调用。状态会保存在本机运行时配置中。</p>
    </section>

    <section className="model-profile-section">
      <div className="section-heading model-profile-heading"><div><span className="eyebrow">Connection profiles</span><h2>模型配置</h2><p>配置保存在本机；API Key 不会从后端回显。</p></div><button className="button primary-button" type="button" onClick={openNew}><Plus size={16} />新增配置</button></div>
      {error && <div className="inline-message error">{error}</div>}
      {message && <div className="inline-message success"><CheckCircle2 size={15} />{message}</div>}
      <div className="model-profile-grid">
        <article className={`card model-profile-card ${runtime?.provider === 'mock' ? 'active' : ''}`}><div className="model-profile-top"><span className="icon-tile"><ShieldCheck size={18} /></span>{runtime?.provider === 'mock' && <span className="badge badge-success">当前使用</span>}</div><h3>本地 Mock</h3><p>无需网络或 API Key，适合演示、离线开发与确定性测试。</p><div className="profile-card-actions"><button className="button secondary-button" type="button" disabled={runtime?.provider === 'mock' || Boolean(busy)} onClick={() => void activate(null)}><Play size={14} />设为活跃</button></div></article>
        {catalog?.profiles.map(profile => <article className={`card model-profile-card ${profile.is_active ? 'active' : ''}`} key={profile.profile_id}><div className="model-profile-top"><span className="icon-tile"><Server size={18} /></span>{profile.is_active && <span className="badge badge-success">当前使用</span>}</div><h3>{profile.name}</h3><p className="mono">{profile.model}</p><dl><div><dt>Base URL</dt><dd>{profile.base_url}</dd></div><div><dt>鉴权</dt><dd>{profile.has_api_key ? 'Bearer Key 已保存' : '无 API Key'}</dd></div><div><dt>输入能力</dt><dd>{profile.input_modalities.join(' + ')}</dd></div><div><dt>已验证</dt><dd>{profile.verified_modalities.length ? profile.verified_modalities.join(' + ') : '尚未测试'}</dd></div></dl><div className="profile-card-actions"><button className="button secondary-button" type="button" onClick={() => void test(profile)} disabled={Boolean(busy)}><Wifi size={14} />{busy === `test:${profile.profile_id}` ? '测试中…' : profile.input_modalities.includes('image') ? '测试文本 + 图片' : '测试文本'}</button><button className="button secondary-button" type="button" onClick={() => void fetchModels(profile)} disabled={Boolean(busy)}><RefreshCw size={14} />模型</button><button className="icon-button compact" type="button" onClick={() => openEdit(profile)} disabled={Boolean(busy)} aria-label={`编辑 ${profile.name}`}><Pencil size={14} /></button><button className="icon-button compact danger" type="button" onClick={() => void remove(profile)} disabled={profile.is_active || Boolean(busy)} aria-label={`删除 ${profile.name}`}><Trash2 size={14} /></button></div>{!profile.is_active && <button className="button primary-button full-button profile-activate" type="button" disabled={Boolean(busy)} onClick={() => void activate(profile.profile_id)}><Play size={14} />设为活跃配置</button>}</article>)}
      </div>
    </section>

    {editing && <div className="modal-backdrop" onMouseDown={event => event.target === event.currentTarget && !busy && setEditing(null)}><section className="profile-editor" role="dialog" aria-modal="true" aria-labelledby="profile-editor-title"><header><div><span className="eyebrow">Model profile</span><h2 id="profile-editor-title">{editing === 'new' ? '新增模型配置' : `编辑 ${editing.name}`}</h2></div><button className="icon-button" type="button" onClick={() => setEditing(null)} disabled={Boolean(busy)} aria-label="关闭"><X size={17} /></button></header><form className="model-config-form" onSubmit={saveProfile}><label><span>配置名称</span><input className="form-input" required maxLength={100} value={form.name} onChange={event => setField('name', event.target.value)} /></label><label><span>API Base URL</span><div className="input-with-icon"><Server size={16} /><input className="form-input" type="url" required value={form.base_url} onChange={event => setField('base_url', event.target.value)} /></div></label><label><span>模型 ID</span><input className="form-input" list="profile-model-options" required value={form.model} onChange={event => setField('model', event.target.value)} /><datalist id="profile-model-options">{modelOptions.map(model => <option key={model} value={model} />)}</datalist></label><label><span>API Key（可选）</span><div className="input-with-icon"><KeyRound size={16} /><input className="form-input" type="password" value={apiKey} disabled={clearKey} onChange={event => setApiKey(event.target.value)} autoComplete="new-password" placeholder={editing !== 'new' && editing.has_api_key ? '已配置；留空保持不变' : '无鉴权服务可留空'} /></div></label>{editing !== 'new' && editing.has_api_key && <label className="clear-key-toggle"><input type="checkbox" checked={clearKey} onChange={event => setClearKey(event.target.checked)} /><span>清除当前保存的 API Key</span></label>}<fieldset><legend>模型输入能力</legend><label className="clear-key-toggle"><input type="checkbox" checked disabled /><span>文本</span></label><label className="clear-key-toggle"><input type="checkbox" checked={form.input_modalities.includes('image')} onChange={event => setField('input_modalities', event.target.checked ? ['text', 'image'] : ['text'])} /><span>图片（保存后必须通过真实图片连接测试）</span></label></fieldset><label><span>Temperature</span><input className="form-input" type="number" min="0" max="2" step="0.1" value={form.temperature} onChange={event => setField('temperature', Number(event.target.value))} /></label><label><span>最大输出 Token</span><input className="form-input" type="number" min="1" max="384000" value={form.max_tokens} onChange={event => setField('max_tokens', Number(event.target.value))} /></label><label><span>请求超时（秒）</span><input className="form-input" type="number" min="1" max="600" value={form.timeout_seconds} onChange={event => setField('timeout_seconds', Number(event.target.value))} /></label><label><span>失败重试次数</span><input className="form-input" type="number" min="1" max="10" value={form.retries} onChange={event => setField('retries', Number(event.target.value))} /></label><div className="profile-editor-actions"><button className="button secondary-button" type="button" onClick={() => setEditing(null)} disabled={Boolean(busy)}>取消</button><button className="button primary-button" disabled={Boolean(busy)} type="submit"><Save size={16} />{busy === 'save' ? '正在保存…' : '保存配置'}</button></div></form><p className="profile-security-note"><ShieldCheck size={14} />密钥以权限 0600 保存在本机 `.data` 配置文件中，接口与日志均不会回显。</p></section></div>}

    <section className="capability-section"><div className="section-heading"><div><span className="eyebrow">Agent capabilities</span><h2>Agent 能力</h2><p>仅列出当前后端已注册的真实处理能力。</p></div></div><div className="agent-capability-grid">{capabilityCards.map(item => { const state = capabilityByName.get(item.capability)?.status; const Icon = item.icon; return <article className="card agent-capability-card" key={item.capability}><div className="capability-card-top"><span className="icon-tile"><Icon size={19} /></span><span className={`badge capability-${state ?? 'unavailable'}`}>{stateLabel(state)}</span></div><h3>{item.title}</h3><p>{item.description}</p><small>{tools.some(tool => tool.name === item.tool) ? '已注册受控工具' : '工具尚未注册'}</small></article> })}</div></section>

    <section className="capability-section"><div className="section-heading"><div><span className="eyebrow">Available tools</span><h2>Tool 能力</h2><p>点击卡片查看权限、前置条件与输入输出字段。</p></div></div><div className="tool-card-grid">{tools.map(tool => { const capability = tool.name === 'inspect_eeg_bundle' ? inspection : tool.name === 'apply_continuous_preprocessing' ? preprocessing : undefined; const state = capability?.status ?? 'available'; const copy = toolCopy[tool.name] ?? { title: '受控分析工具', description: tool.description }; return <button type="button" className="card tool-capability-card capability-detail-trigger" key={tool.name} onClick={() => setSelectedTool(tool)}><div className="capability-card-top"><h3>{copy.title}</h3><span className={`badge capability-${state}`}>{stateLabel(state)}</span></div><p>{copy.description}</p><small>{tool.required_skill ? `需先启用：${skillCopy[tool.required_skill]?.title ?? '相关分析能力'}` : '可由基础工作流调用'}</small></button> })}</div></section>

    <section className="capability-section"><div className="section-heading"><div><span className="eyebrow">Project skills</span><h2>Skill 能力</h2><p>点击卡片查看完整用途、边界、规则及允许调用的 Tool。</p></div></div><div className="skill-card-grid">{skills.map(skill => { const copy = skillCopy[skill.name] ?? { title: '项目分析能力', description: skill.description }; return <button type="button" className="card skill-capability-card capability-detail-trigger" key={skill.name} onClick={() => void openSkill(skill)} disabled={detailBusy}><span className="icon-tile"><ShieldCheck size={18} /></span><h3>{copy.title}</h3><p>{copy.description}</p><div><span>关联工具</span><strong>{skill.allowed_tools.map(friendlyToolName).join('、') || '无'}</strong></div></button> })}</div></section>

    {selectedTool && <div className="drawer-backdrop" onMouseDown={event => event.target === event.currentTarget && setSelectedTool(null)}><aside className="capability-detail-drawer" role="dialog" aria-modal="true" aria-labelledby="tool-detail-title"><header><div><span className="eyebrow">Tool detail</span><h2 id="tool-detail-title">{toolCopy[selectedTool.name]?.title ?? selectedTool.name}</h2></div><button className="icon-button" type="button" onClick={() => setSelectedTool(null)} aria-label="关闭"><X size={17} /></button></header><div className="capability-detail-body">
      <p>{selectedTool.description}</p>
      <dl className="capability-detail-grid"><div><dt>内部名称</dt><dd className="mono">{selectedTool.name}</dd></div><div><dt>权限</dt><dd>{selectedTool.permission_level}</dd></div><div><dt>确认策略</dt><dd>{selectedTool.always_confirm ? '每次确认' : '遵循 Run 权限策略'}</dd></div><div><dt>超时</dt><dd>{selectedTool.timeout_seconds} 秒</dd></div><div><dt>前置 Skill</dt><dd>{selectedTool.required_skill ?? '无'}</dd></div><div><dt>前置 Tool</dt><dd>{selectedTool.required_successful_tool ?? '无'}</dd></div></dl>
      <section><h3>输入字段</h3>{schemaFields(selectedTool.input_schema).length ? <div className="schema-field-list">{schemaFields(selectedTool.input_schema).map(field => <div key={field.name}><strong className="mono">{field.name}</strong><span>{field.type}</span><p>{field.description}</p></div>)}</div> : <p>无输入字段。</p>}</section>
      <section><h3>输出字段</h3>{schemaFields(selectedTool.output_schema).length ? <div className="schema-field-list">{schemaFields(selectedTool.output_schema).map(field => <div key={field.name}><strong className="mono">{field.name}</strong><span>{field.type}</span><p>{field.description}</p></div>)}</div> : <pre className="json-block">{JSON.stringify(selectedTool.output_schema, null, 2)}</pre>}</section>
    </div></aside></div>}

    {selectedSkill && <div className="drawer-backdrop" onMouseDown={event => event.target === event.currentTarget && setSelectedSkill(null)}><aside className="capability-detail-drawer skill-detail-drawer" role="dialog" aria-modal="true" aria-labelledby="skill-detail-title"><header><div><span className="eyebrow">Skill detail</span><h2 id="skill-detail-title">{skillCopy[selectedSkill.name]?.title ?? selectedSkill.name}</h2></div><button className="icon-button" type="button" onClick={() => setSelectedSkill(null)} aria-label="关闭"><X size={17} /></button></header><div className="capability-detail-body"><p><strong className="mono">{selectedSkill.name}</strong></p><p>{selectedSkill.description}</p><div className="skill-tools-detail"><span>允许调用的 Tool</span><strong>{selectedSkill.allowed_tools.map(friendlyToolName).join('、') || '无'}</strong></div><div className="markdown-report skill-instructions"><ReactMarkdown remarkPlugins={[remarkGfm]}>{selectedSkill.instructions}</ReactMarkdown></div></div></aside></div>}

    <section className="card environment-card"><div><span className="icon-tile"><CheckCircle2 size={18} /></span><span><strong>本地分析环境</strong><small>数据检查：{stateLabel(inspection?.status)} · 连续预处理：{stateLabel(preprocessing?.status)} · MATLAB 配置：{Boolean(matlab.configured) ? '已就绪' : '待配置'}</small></span></div><p>路径与底层变量不会显示在此页面；具体错误会在分析任务失败时以用户可读的方式提示。</p></section>
  </div>
}

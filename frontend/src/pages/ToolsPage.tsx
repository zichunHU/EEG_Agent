import { Check, KeyRound, RotateCcw, Save, Server, ShieldCheck, Sparkles } from 'lucide-react'
import { FormEvent, useCallback, useEffect, useState } from 'react'
import {
  Capability, configureModel, listCapabilities, listSkills, listTools, matlabStatus,
  modelStatus, resetModel, RuntimeModelStatus, SkillSpec, ToolSpec,
} from '../api'

export default function ToolsPage() {
  const [tools, setTools] = useState<ToolSpec[]>([])
  const [skills, setSkills] = useState<SkillSpec[]>([])
  const [capabilities, setCapabilities] = useState<Capability[]>([])
  const [model, setModel] = useState<RuntimeModelStatus | null>(null)
  const [matlab, setMatlab] = useState<Record<string, unknown>>({})
  const [baseUrl, setBaseUrl] = useState('https://api.deepseek.com/v1')
  const [modelName, setModelName] = useState('deepseek-chat')
  const [apiKey, setApiKey] = useState('')
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  const load = useCallback(async () => {
    try {
      const [nextTools, nextSkills, nextCapabilities, nextModel, nextMatlab] = await Promise.all([
        listTools(), listSkills(), listCapabilities(), modelStatus(), matlabStatus(),
      ])
      setTools(nextTools); setSkills(nextSkills); setCapabilities(nextCapabilities)
      setModel(nextModel); setMatlab(nextMatlab)
      if (nextModel.provider === 'openai_compatible') {
        setBaseUrl(nextModel.base_url ?? ''); setModelName(nextModel.model)
      }
    } catch (caught) { setError(caught instanceof Error ? caught.message : '系统状态加载失败') }
  }, [])

  useEffect(() => { void load() }, [load])

  const save = async (event: FormEvent) => {
    event.preventDefault(); setBusy(true); setError(''); setMessage('')
    try {
      const next = await configureModel({
        provider: 'openai_compatible', base_url: baseUrl.trim(), model: modelName.trim(),
        ...(apiKey ? { api_key: apiKey } : {}),
      })
      setModel(next); setApiKey(''); setMessage('模型 API 已启用，新 Run 将使用此配置。')
    } catch (caught) { setError(caught instanceof Error ? caught.message : '模型配置失败') }
    finally { setBusy(false) }
  }

  const useMock = async () => {
    setBusy(true); setError(''); setMessage('')
    try { setModel(await resetModel()); setApiKey(''); setMessage('已恢复安全的 Mock 模型。') }
    catch (caught) { setError(caught instanceof Error ? caught.message : '重置失败') }
    finally { setBusy(false) }
  }

  return <div>
    <div className="page-header"><span className="eyebrow">Workspace settings</span><h2>模型与项目能力</h2>
      <p>连接你的模型服务，并查看 EEG Agent 当前可调用的本地能力。</p></div>

    <section className="settings-hero">
      <div className="settings-intro"><span className="icon-tile"><Sparkles size={20} /></span>
        <div><span className="eyebrow">Model connection</span><h3>添加模型 API</h3>
          <p>支持 DeepSeek、Qwen、vLLM、SGLang 等 OpenAI-compatible 服务。</p></div></div>
      <div className={`connection-pill ${model?.provider === 'openai_compatible' ? 'connected' : ''}`}>
        <span className="status-dot" />{model?.provider === 'openai_compatible' ? `${model.model} 已连接` : '当前使用 Mock'}
      </div>
    </section>

    <div className="settings-layout">
      <form className="card model-form" onSubmit={save}>
        <div className="form-group"><label htmlFor="base-url">API Base URL</label>
          <div className="input-with-icon"><Server size={17} /><input id="base-url" className="form-input" type="url"
            required value={baseUrl} onChange={event => setBaseUrl(event.target.value)} placeholder="https://api.example.com/v1" /></div>
          <small>填写服务商提供的 OpenAI-compatible API 根地址。</small></div>
        <div className="form-group"><label htmlFor="model-name">模型名称</label>
          <input id="model-name" className="form-input" required value={modelName}
            onChange={event => setModelName(event.target.value)} placeholder="例如 deepseek-chat" /></div>
        <div className="form-group"><label htmlFor="api-key">API Key</label>
          <div className="input-with-icon"><KeyRound size={17} /><input id="api-key" className="form-input" type="password"
            value={apiKey} onChange={event => setApiKey(event.target.value)} autoComplete="new-password"
            placeholder={model?.has_api_key ? '已配置；留空将不沿用旧 Key' : 'sk-••••••••••••'} /></div>
          <small>保存成功后输入框会清空，后端不会把 Key 返回给浏览器。</small></div>
        {error && <div className="inline-message error">{error}</div>}
        {message && <div className="inline-message success"><Check size={15} />{message}</div>}
        <div className="button-row form-actions"><button className="btn btn-primary" disabled={busy} type="submit">
          <Save size={16} />{busy ? '正在应用…' : '保存并启用'}</button>
          <button className="btn btn-secondary" disabled={busy || model?.provider === 'mock'} type="button" onClick={() => void useMock()}>
            <RotateCcw size={15} />恢复 Mock</button></div>
      </form>

      <aside className="card security-card"><div className="security-icon"><ShieldCheck size={24} /></div><h3>仅在本次服务中保存</h3>
        <p>API 配置只保存在后端进程内存，不写入数据库、项目文件或浏览器存储。</p>
        <ul className="clean-list"><li><Check size={14} />服务重启后自动清除</li><li><Check size={14} />API Key 永不通过接口回显</li>
          <li><Check size={14} />可随时恢复确定性 Mock</li></ul>
        <div className="config-summary"><span>Provider</span><strong>{model?.provider ?? '加载中'}</strong>
          <span>API Key</span><strong>{model?.has_api_key ? '已安全加载' : '未配置'}</strong></div></aside>
    </div>

    <h3 className="section-title">能力概览</h3>
    <div className="grid-3 capability-grid">{capabilities.map(item => <div className="card capability-card" key={item.name}>
      <div className="card-title">{item.name}<span className={`badge capability-${item.status}`}>{item.status}</span></div>
      <p className="muted">{item.detail}</p></div>)}</div>

    <div className="grid-2 catalog-grid"><div><h3 className="section-title">项目 Skills</h3>{skills.map(skill => <div className="card compact-card" key={skill.name}>
      <div className="card-title">/{skill.name}</div><p>{skill.description}</p><small>允许工具：{skill.allowed_tools.join('、') || '无'}</small></div>)}</div>
      <div><h3 className="section-title">注册 Tools</h3>{tools.map(tool => <div className="card compact-card" key={tool.name}>
        <div className="card-title">{tool.name}<span className="badge badge-info">{tool.permission_level}</span></div>
        <p>{tool.description}</p><small>{tool.required_skill ? `需要 Skill：${tool.required_skill}` : '核心工具，无前置 Skill'}{tool.always_confirm ? ' · 每次执行均需确认' : ''}</small></div>)}</div></div>
    <details className="system-details"><summary>MATLAB 系统信息（已脱敏）</summary><pre className="json-block">{JSON.stringify(matlab, null, 2)}</pre></details>
  </div>
}

const API_BASE = '/api'

export interface RunGoal {
  goal: string
  audience: string | null
  constraints: Record<string, unknown>
}

export interface RunRecord {
  run_id: string
  goal: RunGoal
  status: string
  max_turns: number
  turn_count: number
  auto_allow_tools: string[]
  final_response: string | null
  error: string | null
  created_at: string
  updated_at: string
}

export interface PlannerDecision {
  reasoning_summary: string
  action: string
  skill_name: string | null
  tool_name: string | null
  tool_input: Record<string, unknown>
  question: string | null
  final_response: string | null
  expected_observation: string | null
  risk_level: string
}

export interface Observation {
  status: string
  content: unknown
  error_code: string | null
  message: string | null
  truncated: boolean
}

export interface AgentStep {
  step_id: string
  run_id: string
  sequence: number
  plan: PlannerDecision
  observation: Observation | null
  verification: { status: string; reasoning_summary: string; missing_requirements: string[] } | null
  created_at: string
  updated_at: string
}

export interface PermissionRequest {
  request_id: string
  run_id: string
  step_id: string
  tool_name: string
  tool_input: Record<string, unknown>
  reason: string
  risk_level: string
  status: string
  created_at: string
}

export interface UserInputRequest {
  request_id: string
  run_id: string
  step_id: string
  question: string
  status: string
  created_at: string
}

export interface UploadedFile {
  file_id: string
  run_id: string
  original_name: string
  relative_path: string
  size_bytes: number
  sha256: string
  media_type: string | null
  created_at: string
}

export interface EegInfo {
  run_id: string
  file_id: string
  file_name: string
  channel_names: string[]
  channel_types: string[]
  channel_units: string[]
  channel_count: number
  eeg_channel_count: number
  auxiliary_channel_count: number
  sampling_rate: number
  duration: number
  sample_count: number
}

export interface EegRawWindow {
  run_id: string
  file_id: string
  channel_names: string[]
  channel_types: string[]
  channel_units: string[]
  sampling_rate: number
  start: number
  end: number
  sample_count: number
  data: Array<Array<number | null>>
}

export interface EegDatasetContext {
  runId: string
  fileId: string
  name: string
  size: number
  format: string
  info: EegInfo
}

export interface Artifact {
  artifact_id: string
  run_id: string
  artifact_type: string
  relative_path: string
  created_by_step: string | null
  description: string
  size_bytes: number
  sha256: string
  created_at: string
}

export interface RunDetail {
  run: RunRecord
  pending_permission: PermissionRequest | null
  pending_user_input: UserInputRequest | null
  files: UploadedFile[]
  artifacts: Artifact[]
  active_skills: string[]
  steps: AgentStep[]
  dataset_versions?: Array<{ version_id: string; stage: string; parent_version_id: string | null }>
  reviews?: ReviewRequest[]
  visual_evidence?: Array<{ visual_id: string; relative_path: string; selected: boolean }>
  vision_consent?: { profile_id: string; source_kinds: string[] } | null
  paradigm: ParadigmConfig
}

export interface ParadigmConfig {
  paradigm_id: string
  name: string
  description: string
  events: Record<string, string>
  conditions: Record<string, {
    label: string
    event_codes: string[]
    role: 'reference' | 'target' | 'comparison' | 'other'
  }>
  responses: {
    correct: string[]
    incorrect: string[]
    boundary: string[]
  }
  recording: {
    crop_after_balanced_block: boolean
    block_boundary_events: string[]
  }
  erp: {
    epoch_window_seconds: [number, number]
    baseline_window_seconds: [number, number]
    reference_condition: string | null
    components: Record<string, {
      time_window_seconds: [number, number]
      roi_channels: string[]
    }>
    aggregates: Record<string, string[]>
    plot_channels: string[]
    difference_channel: string | null
    topography_times_seconds: number[]
  }
  tfr: {
    conditions: string[]
    channels: string[]
    frequency_hz: [number, number]
    epoch_window_seconds: [number, number]
    baseline_window_seconds: [number, number]
    bands: Record<string, { frequency_hz: [number, number] }>
  }
}

export interface ReviewRequest {
  review_id: string
  run_id: string
  kind: 'recording' | 'continuous' | 'ica' | 'epoch' | 'vision'
  proposal_hash: string
  execution_config_hash: string
  parent_version_id: string | null
  status: 'pending' | 'approved' | 'rejected'
  proposal: Record<string, unknown>
  candidate_ids: string[]
  selected_candidate_ids: string[]
  config_overrides: Record<string, unknown>
  feedback: string | null
  created_at: string
}

export interface ToolSpec {
  name: string
  description: string
  input_schema: Record<string, unknown>
  output_schema: Record<string, unknown>
  permission_level: string
  required_skill: string | null
  always_confirm: boolean
  required_successful_tool: string | null
  timeout_seconds: number
}

export interface SkillSpec {
  name: string
  description: string
  allowed_tools: string[]
}

export interface SkillDetail extends SkillSpec {
  instructions: string
}

export interface RagStatus {
  enabled: boolean
  transport: 'local' | 'http'
  ready: boolean
  detail: string
}

export interface Capability {
  name: string
  status: 'available' | 'unconfigured' | 'unavailable'
  detail: string
}

export interface RuntimeModelStatus {
  provider: 'mock' | 'openai_compatible'
  model: string
  base_url: string | null
  configured: boolean
  has_api_key: boolean
  profile_id: string | null
  profile_name: string | null
  temperature: number | null
  max_tokens: number | null
  persistence: 'memory_only' | 'local_file'
  input_modalities: string[]
  verified_input_modalities: string[]
}

export interface ModelProfile {
  profile_id: string
  name: string
  base_url: string
  model: string
  has_api_key: boolean
  temperature: number
  max_tokens: number
  timeout_seconds: number
  retries: number
  input_modalities: Array<'text' | 'image'>
  verified_modalities: Array<'text' | 'image'>
  last_verified_at: string | null
  is_active: boolean
  created_at: string
  updated_at: string
}

export interface ModelProfileCatalog {
  active_profile_id: string | null
  runtime: RuntimeModelStatus
  profiles: ModelProfile[]
}

export interface ModelProfileWrite {
  name: string
  base_url: string
  model: string
  api_key?: string | null
  temperature: number
  max_tokens: number
  timeout_seconds: number
  retries: number
  input_modalities: Array<'text' | 'image'>
}

export interface ModelConnectionTest {
  ok: true
  model: string
  latency_ms: number
  token_parameter: 'max_completion_tokens' | 'max_tokens'
  tested_modalities: Array<'text' | 'image'>
  vision_verified: boolean
}

function normalizeModelProfileCatalog(catalog: ModelProfileCatalog): ModelProfileCatalog {
  const profiles = (catalog.profiles ?? []).map(profile => ({
    ...profile,
    input_modalities: profile.input_modalities?.length
      ? profile.input_modalities
      : (['text'] as ModelProfile['input_modalities']),
    verified_modalities: profile.verified_modalities ?? [],
    last_verified_at: profile.last_verified_at ?? null,
  }))
  return {
    ...catalog,
    active_profile_id: catalog.active_profile_id ?? null,
    profiles,
    runtime: {
      ...catalog.runtime,
      input_modalities: catalog.runtime.input_modalities?.length
        ? catalog.runtime.input_modalities
        : ['text'],
      verified_input_modalities: catalog.runtime.verified_input_modalities ?? [],
    },
  }
}

export interface RunDeleteResult {
  deleted_run_ids: string[]
  deleted_count: number
  reclaimed_bytes: number
  warnings: string[]
}

export interface AgentEvent {
  event_id: number
  run_id: string
  event_type: string
  payload: Record<string, unknown>
  created_at: string
}

export interface RunCreateBody {
  goal: string
  audience: string | null
  constraints?: Record<string, unknown>
  max_turns?: number
  auto_allow_tools?: string[]
  permission_mode?: 'manual' | 'auto'
}

export const defaultRunPermissionMode = 'auto' as const

async function request<T>(path: string, init: RequestInit = {}, timeoutMs = 60_000): Promise<T> {
  const controller = new AbortController()
  let timedOut = false
  const forwardAbort = () => controller.abort()
  if (init.signal?.aborted) controller.abort()
  else init.signal?.addEventListener('abort', forwardAbort, { once: true })
  const timeout = globalThis.setTimeout(() => {
    timedOut = true
    controller.abort()
  }, timeoutMs)
  try {
    const response = await fetch(`${API_BASE}${path}`, { ...init, signal: controller.signal })
    if (!response.ok) {
      let detail = `HTTP ${response.status}`
      try {
        const body = await response.json()
        detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body)
      } catch {
        detail = await response.text()
      }
      throw new Error(detail)
    }
    if (response.status === 204) return undefined as T
    return response.json() as Promise<T>
  } catch (caught) {
    if (timedOut) throw new Error(`请求超时（${Math.ceil(timeoutMs / 1000)} 秒）：${path}`)
    throw caught
  } finally {
    globalThis.clearTimeout(timeout)
    init.signal?.removeEventListener('abort', forwardAbort)
  }
}

export const createRun = (body: RunCreateBody) =>
  request<RunDetail>('/runs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
export const listParadigms = () => request<ParadigmConfig[]>('/paradigms')

export async function uploadFiles(runId: string, files: File[]): Promise<{ files: UploadedFile[] }> {
  const form = new FormData()
  files.forEach(file => form.append('files', file))
  return request(`/runs/${runId}/uploads`, { method: 'POST', body: form }, 10 * 60_000)
}

export const getEegInfo = (runId: string, fileId: string) => {
  const query = new URLSearchParams({ run_id: runId, file_id: fileId })
  return request<EegInfo>(`/eeg/info?${query}`)
}

export async function getEegDataset(runId: string, fileId: string): Promise<EegDatasetContext> {
  const [detail, info] = await Promise.all([getRun(runId), getEegInfo(runId, fileId)])
  const uploaded = detail.files.find(file => file.file_id === fileId)
  if (!uploaded) throw new Error('组长后端没有返回该 EEG 数据集的上传记录。')
  return {
    runId,
    fileId,
    name: uploaded.original_name,
    size: uploaded.size_bytes,
    format: uploaded.original_name.split('.').pop()?.toLowerCase() ?? '',
    info,
  }
}

export function getEegRaw(
  runId: string,
  fileId: string,
  start: number,
  end: number,
  channels?: string[],
  signal?: AbortSignal,
) {
  const query = new URLSearchParams({
    run_id: runId,
    file_id: fileId,
    start: String(start),
    end: String(end),
  })
  channels?.forEach(channel => query.append('channels', channel))
  return request<EegRawWindow>(`/eeg/raw?${query}`, { signal })
}

export const getRun = (runId: string) => request<RunDetail>(`/runs/${runId}`)
export const listRuns = () => request<RunRecord[]>('/runs')
export const deleteRuns = (body:
  | { mode: 'selected'; run_ids: string[] }
  | { mode: 'all'; confirmation: '清空全部' },
) => request<RunDeleteResult>('/runs/delete', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})
export const listRunArtifacts = (runId: string) =>
  request<Artifact[]>(`/runs/${encodeURIComponent(runId)}/artifacts`)
export const runEventsUrl = (runId: string, after = 0) =>
  `${API_BASE}/runs/${encodeURIComponent(runId)}/events?after=${Math.max(0, after)}`
export const artifactDownloadUrl = (runId: string, artifactId: string) =>
  `${API_BASE}/runs/${encodeURIComponent(runId)}/artifacts/${encodeURIComponent(artifactId)}`
export async function readArtifactText(runId: string, artifactId: string) {
  const response = await fetch(artifactDownloadUrl(runId, artifactId))
  if (!response.ok) throw new Error(`读取报告产物失败（HTTP ${response.status}）`)
  return response.text()
}
export const continueRun = (runId: string) => request(`/runs/${runId}/continue`, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: '{}',
})
export const cancelRun = (runId: string) => request(`/runs/${runId}/cancel`, { method: 'POST' })
export const answerInput = (runId: string, requestId: string, answer: string) =>
  request(`/runs/${runId}/input`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ request_id: requestId, answer }),
  })
export const decidePermission = (requestId: string, decision: 'approve' | 'reject', scope?: 'once' | 'run') =>
  request(`/permissions/${requestId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ decision, scope: decision === 'approve' ? scope ?? 'once' : undefined }),
  })
export const decideReview = (
  runId: string,
  review: ReviewRequest,
  decision: 'approve' | 'reject',
  selectedCandidateIds: string[] = review.selected_candidate_ids,
  configOverrides: Record<string, unknown> = review.config_overrides,
) => request<ReviewRequest>(`/runs/${runId}/reviews/${review.review_id}`, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({
    decision,
    proposal_hash: review.proposal_hash,
    selected_candidate_ids: selectedCandidateIds,
    config_overrides: configOverrides,
  }),
})
export const listTools = () => request<ToolSpec[]>('/tools')
export const listSkills = () => request<SkillSpec[]>('/skills')
export const getSkill = (name: string) =>
  request<SkillDetail>(`/skills/${encodeURIComponent(name)}`)
export const listCapabilities = () => request<Capability[]>('/capabilities')
export const getRagStatus = () => request<RagStatus>('/rag/status')
export const setRagEnabled = (enabled: boolean) =>
  request<RagStatus>('/rag/settings', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ enabled }),
  }, 10 * 60_000)
export const listModelProfiles = () =>
  request<ModelProfileCatalog>('/model-profiles').then(normalizeModelProfileCatalog)
export const createModelProfile = (body: ModelProfileWrite) =>
  request<ModelProfile>('/model-profiles', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
export const updateModelProfile = (profileId: string, body: ModelProfileWrite) =>
  request<ModelProfile>(`/model-profiles/${encodeURIComponent(profileId)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
export const deleteModelProfile = (profileId: string) =>
  request<void>(`/model-profiles/${encodeURIComponent(profileId)}`, { method: 'DELETE' })
export const activateModelProfile = (profileId: string | null) =>
  request<ModelProfileCatalog>('/model-profiles/active', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ profile_id: profileId }),
  })
export const testModelProfile = (profileId: string) =>
  request<ModelConnectionTest>(`/model-profiles/${encodeURIComponent(profileId)}/test`, {
    method: 'POST',
  }, 10 * 60_000)
export const fetchProfileModels = (profileId: string) =>
  request<{ models: string[] }>(`/model-profiles/${encodeURIComponent(profileId)}/models`, {
    method: 'GET',
  })
export const matlabStatus = () => request<Record<string, unknown>>('/system/matlab')

export const statusLabel = (status: string) => ({
  created: '待启动',
  queued: '排队中',
  running: '执行中',
  need_permission: '等待授权',
  need_user_input: '等待输入',
  interrupted: '已暂停',
  completed: '已完成',
  failed: '失败',
  max_turns_reached: '达到轮数上限',
  cancelled: '已取消',
}[status] ?? status)

export const statusBadgeClass = (status: string) => {
  if (status === 'completed') return 'badge-success'
  if (['failed', 'cancelled', 'max_turns_reached'].includes(status)) return 'badge-error'
  if (['need_permission', 'need_user_input', 'interrupted'].includes(status)) return 'badge-warning'
  return 'badge-info'
}

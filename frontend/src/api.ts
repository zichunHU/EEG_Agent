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
  sequence: number
  plan: PlannerDecision
  observation: Observation | null
  verification: { status: string; reasoning_summary: string; missing_requirements: string[] } | null
  created_at: string
}

export interface PermissionRequest {
  request_id: string
  tool_name: string
  tool_input: Record<string, unknown>
  reason: string
  risk_level: string
}

export interface UserInputRequest {
  request_id: string
  question: string
}

export interface UploadedFile {
  file_id: string
  original_name: string
  relative_path: string
  size_bytes: number
}

export interface Artifact {
  artifact_id: string
  artifact_type: string
  relative_path: string
  description: string
  size_bytes: number
}

export interface RunDetail {
  run: RunRecord
  pending_permission: PermissionRequest | null
  pending_user_input: UserInputRequest | null
  files: UploadedFile[]
  artifacts: Artifact[]
  active_skills: string[]
  steps: AgentStep[]
}

export interface ToolSpec {
  name: string
  description: string
  permission_level: string
  required_skill: string | null
  always_confirm: boolean
}

export interface SkillSpec {
  name: string
  description: string
  allowed_tools: string[]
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
  persistence: 'memory_only'
}

export interface RuntimeModelUpdate {
  provider: 'openai_compatible'
  base_url: string
  model: string
  api_key?: string
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init)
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
  return response.json() as Promise<T>
}

export const createRun = (body: { goal: string; audience: string; max_turns?: number }) =>
  request<RunDetail>('/runs', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  })

export async function uploadFiles(runId: string, files: File[]): Promise<void> {
  const form = new FormData()
  files.forEach(file => form.append('files', file))
  await request(`/runs/${runId}/uploads`, { method: 'POST', body: form })
}

export const getRun = (runId: string) => request<RunDetail>(`/runs/${runId}`)
export const listRuns = () => request<RunRecord[]>('/runs')
export const continueRun = (runId: string) => request(`/runs/${runId}/continue`, {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
})
export const cancelRun = (runId: string) => request(`/runs/${runId}/cancel`, { method: 'POST' })
export const answerInput = (runId: string, requestId: string, answer: string) =>
  request(`/runs/${runId}/input`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ request_id: requestId, answer }),
  })
export const decidePermission = (requestId: string, decision: 'approve' | 'reject', scope?: 'once' | 'run') =>
  request(`/permissions/${requestId}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ decision, scope: decision === 'approve' ? scope ?? 'once' : undefined }),
  })
export const listTools = () => request<ToolSpec[]>('/tools')
export const listSkills = () => request<SkillSpec[]>('/skills')
export const listCapabilities = () => request<Capability[]>('/capabilities')
export const modelStatus = () => request<RuntimeModelStatus>('/system/model')
export const configureModel = (body: RuntimeModelUpdate) => request<RuntimeModelStatus>('/system/model', {
  method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
})
export const resetModel = () => request<RuntimeModelStatus>('/system/model/reset', { method: 'POST' })
export const matlabStatus = () => request<Record<string, unknown>>('/system/matlab')

export const statusLabel = (status: string) => ({
  created: '待启动', queued: '排队中', running: '执行中', need_permission: '等待授权',
  need_user_input: '等待输入', interrupted: '已暂停', completed: '已完成', failed: '失败',
  max_turns_reached: '达到轮数上限', cancelled: '已取消',
}[status] ?? status)

export const statusBadgeClass = (status: string) => {
  if (status === 'completed') return 'badge-success'
  if (['failed', 'cancelled', 'max_turns_reached'].includes(status)) return 'badge-error'
  if (['need_permission', 'need_user_input', 'interrupted'].includes(status)) return 'badge-warning'
  return 'badge-info'
}

import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { RunDetail } from '../api'
import RunTracePanel from './RunTracePanel'

const detail: RunDetail = {
  run: {
    run_id: 'run_waiting',
    goal: { goal: '分析真实 ERP', audience: null, constraints: {} },
    status: 'need_user_input',
    max_turns: 20,
    turn_count: 1,
    auto_allow_tools: [],
    final_response: null,
    error: null,
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-01T00:00:00Z',
  },
  pending_permission: null,
  pending_user_input: {
    request_id: 'input_1',
    run_id: 'run_waiting',
    step_id: 'step_1',
    question: '请选择事件编码',
    status: 'pending',
    created_at: '2026-01-01T00:00:00Z',
  },
  files: [],
  artifacts: [],
  active_skills: ['erp-analysis'],
  steps: [],
}

describe('RunTracePanel', () => {
  it('shows the real backend question and submits research parameters', async () => {
    const user = userEvent.setup()
    const refresh = vi.fn()
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      status: 202,
      json: async () => ({ run_id: 'run_waiting', status: 'queued' }),
    }))
    render(<RunTracePanel detail={detail} onRefresh={refresh} />)

    expect(screen.getByText('请选择事件编码')).toBeInTheDocument()
    await user.type(screen.getByPlaceholderText(/在这里输入研究参数/), '使用 S 11')
    await user.click(screen.getByRole('button', { name: '提交并继续分析' }))

    expect(fetch).toHaveBeenCalledWith(
      '/api/runs/run_waiting/input',
      expect.objectContaining({ method: 'POST' }),
    )
    expect(refresh).toHaveBeenCalled()
    vi.unstubAllGlobals()
  })
})

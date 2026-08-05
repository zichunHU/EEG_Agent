import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { RunDetail } from '../api'
import { p300Paradigm } from '../test/paradigmFixtures'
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
  paradigm: p300Paradigm,
}

describe('RunTracePanel', () => {
  afterEach(() => vi.unstubAllGlobals())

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
  })

  it('shows a review proposal and approves it before continuing', async () => {
    const user = userEvent.setup()
    const refresh = vi.fn()
    const reviewDetail: RunDetail = {
      ...detail,
      pending_user_input: null,
      dataset_versions: [{
        version_id: 'version_recording',
        stage: 'recording',
        parent_version_id: null,
      }],
      reviews: [{
        review_id: 'review_epoch',
        run_id: 'run_waiting',
        kind: 'epoch',
        proposal_hash: 'a'.repeat(64),
        execution_config_hash: 'b'.repeat(64),
        parent_version_id: 'version_recording',
        status: 'pending',
        proposal: { event_types: ['1', '2'], epoch_window_seconds: [-0.2, 0.8] },
        candidate_ids: ['epoch:3'],
        selected_candidate_ids: [],
        config_overrides: {},
        feedback: null,
        created_at: '2026-01-01T00:00:00Z',
      }],
    }
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => reviewDetail.reviews?.[0],
    }))

    render(<RunTracePanel detail={reviewDetail} onRefresh={refresh} />)

    expect(screen.getByText('科学 Review：EPOCH')).toBeInTheDocument()
    expect(screen.getByText(/当前数据版本：version_recording/)).toBeInTheDocument()
    expect(screen.getByText(/只会删除你勾选的坏 epoch/)).toBeInTheDocument()
    await user.click(screen.getByRole('checkbox', { name: /epoch:3/ }))
    await user.click(screen.getByRole('button', { name: /Approve 并继续/ }))

    expect(fetch).toHaveBeenCalledWith(
      '/api/runs/run_waiting/reviews/review_epoch',
      expect.objectContaining({
        method: 'POST',
        body: expect.stringContaining('"epoch:3"'),
      }),
    )
    expect(refresh).toHaveBeenCalled()
  })

  it('shows permission reason and scope before allowing a tool', async () => {
    const user = userEvent.setup()
    const refresh = vi.fn()
    const permissionDetail: RunDetail = {
      ...detail,
      run: { ...detail.run, status: 'need_permission' },
      pending_user_input: null,
      pending_permission: {
        request_id: 'permission_1',
        run_id: 'run_waiting',
        step_id: 'step_2',
        tool_name: 'apply_epoch_decision',
        tool_input: { dataset_version_id: 'version_recording' },
        reason: '将生成新的 epoch 数据版本',
        risk_level: 'confirm',
        status: 'pending',
        created_at: '2026-01-01T00:00:00Z',
      },
    }
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      status: 202,
      json: async () => ({ run_id: 'run_waiting', status: 'queued' }),
    }))

    render(<RunTracePanel detail={permissionDetail} onRefresh={refresh} />)

    expect(screen.getByText(/apply_epoch_decision：将生成新的 epoch 数据版本/)).toBeInTheDocument()
    expect(screen.getByText(/影响范围：仅当前规范化工具输入/)).toBeInTheDocument()
    expect(screen.getByText(/此操作不是科学参数 Review/)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: '允许一次' }))

    expect(fetch).toHaveBeenCalledWith(
      '/api/permissions/permission_1',
      expect.objectContaining({
        method: 'POST',
        body: expect.stringContaining('"scope":"once"'),
      }),
    )
    expect(refresh).toHaveBeenCalled()
  })
})

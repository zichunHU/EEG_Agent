import { act, render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { p300Paradigm } from '../test/paradigmFixtures'
import RunWorkspacePage from './RunWorkspacePage'

class FakeEventSource {
  static current: FakeEventSource | null = null
  onopen: ((event: Event) => void) | null = null
  onerror: ((event: Event) => void) | null = null
  private listeners = new Map<string, EventListener[]>()

  constructor(public readonly url: string) {
    FakeEventSource.current = this
  }

  addEventListener(type: string, listener: EventListener) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), listener])
  }

  close() {}

  emit(type: string, data: unknown, lastEventId = '1') {
    const event = new MessageEvent(type, { data: JSON.stringify(data), lastEventId })
    this.listeners.get(type)?.forEach(listener => listener(event))
  }
}

const detail = {
  run: {
    run_id: 'run_ica_progress',
    goal: { goal: 'P300 oddball', audience: null, constraints: { paradigm_id: 'p300-oddball' } },
    status: 'running',
    max_turns: 40,
    turn_count: 8,
    auto_allow_tools: [],
    final_response: null,
    error: null,
    created_at: '2026-08-02T06:00:00Z',
    updated_at: '2026-08-02T06:10:00Z',
  },
  pending_permission: null,
  pending_user_input: null,
  files: [],
  artifacts: [],
  active_skills: ['erp-analysis'],
  steps: [],
  paradigm: p300Paradigm,
}

describe('RunWorkspacePage ICA progress', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    FakeEventSource.current = null
  })

  it('shows streamed runica iteration and ICA input metadata', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => detail,
    }))
    vi.stubGlobal('EventSource', FakeEventSource)

    render(
      <MemoryRouter initialEntries={['/runs/run_ica_progress']}>
        <Routes><Route path="/runs/:runId" element={<RunWorkspacePage />} /></Routes>
      </MemoryRouter>,
    )
    await screen.findByText('P300 oddball')

    act(() => {
      FakeEventSource.current?.emit('fit_ica.progress', {
        event_id: 22,
        run_id: 'run_ica_progress',
        event_type: 'fit_ica.progress',
        created_at: '2026-08-02T06:12:00Z',
        payload: {
          started_at: '2026-08-02T06:10:00Z',
          elapsed_time: 125,
          iteration: 50,
          max_iterations: 512,
          status: 'running',
          channel_count: 64,
          point_count: 646200,
          sampling_rate_hz: 250,
          message: 'step 50 - lrate 0.001, wchange 0.00001',
        },
      })
    })

    expect(screen.getByText('第 50 / 512 轮')).toBeInTheDocument()
    expect(screen.getByText('已运行 2分 5秒')).toBeInTheDocument()
    expect(screen.getByText('通道：64')).toBeInTheDocument()
    expect(screen.getByText('数据点：646,200')).toBeInTheDocument()
    expect(screen.getByText('采样率：250 Hz')).toBeInTheDocument()
  })
})

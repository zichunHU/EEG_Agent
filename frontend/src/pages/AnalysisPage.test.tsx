import { render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import AnalysisPage from './AnalysisPage'

function jsonResponse(body: unknown) {
  return { ok: true, status: 200, json: async () => body }
}

function textResponse(body: unknown) {
  return { ok: true, status: 200, text: async () => JSON.stringify(body) }
}

describe('AnalysisPage ERP results', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    globalThis.localStorage.clear()
  })

  it('renders the staged workbench ERP schema without requiring legacy peak fields', async () => {
    const artifact = {
      artifact_id: 'erp-result',
      run_id: 'run-new',
      artifact_type: 'json',
      relative_path: 'erp_abc_erp_result.json',
      created_by_step: null,
      description: 'ERP result',
      size_bytes: 100,
      sha256: 'abc',
      created_at: '2026-01-01T00:00:00Z',
    }
    const detail = {
      run: {
        run_id: 'run-new',
        goal: { goal: 'EEG', audience: null, constraints: {} },
        status: 'completed',
        max_turns: 10,
        turn_count: 10,
        auto_allow_tools: [],
        final_response: null,
        error: null,
        created_at: '2026-01-01T00:00:00Z',
        updated_at: '2026-01-01T00:00:00Z',
      },
      pending_permission: null,
      pending_user_input: null,
      files: [],
      artifacts: [artifact],
      active_skills: [],
      steps: [],
    }
    const result = {
      conditions: {
        correct_ui: 44,
        semantic_error: 42,
        attribute_error: 43,
        structural_error: 44,
        information_missing: 44,
        all_errors: 173,
      },
      components: [{
        component: 'N400',
        condition: 'semantic_error',
        reference: 'correct_ui',
        n_condition: 42,
        n_reference: 44,
        mean_difference_uv: -1.234,
        cohens_d: -0.42,
        bootstrap_ci95_uv: [-2.1, -0.3],
        permutation_p_exploratory: 0.02,
        permutation_p_holm: 0.08,
      }],
      bootstrap_iterations: 2000,
      permutation_iterations: 5000,
      random_seed: 20260726,
      inference_scope: 'within-subject exploratory; not population inference',
    }
    vi.stubGlobal('fetch', vi.fn(async (input: string | URL | Request) => {
      const url = String(input)
      if (url === '/api/runs/run-new') return jsonResponse(detail)
      if (url === '/api/runs/run-new/artifacts/erp-result') return textResponse(result)
      throw new Error(`unexpected request: ${url}`)
    }))

    render(
      <MemoryRouter initialEntries={['/analysis?run_id=run-new&tab=erp']}>
        <Routes><Route path="/analysis" element={<AnalysisPage />} /></Routes>
      </MemoryRouter>,
    )

    expect(await screen.findByText('5 个基础条件')).toBeInTheDocument()
    expect(screen.getByText(/N400 · semantic_error/)).toBeInTheDocument()
    expect(screen.getByText('-1.234 μV')).toBeInTheDocument()
  })
})

import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import ToolsPage from './ToolsPage'

function response(body: unknown) {
  return { ok: true, status: 200, json: async () => body }
}

describe('Tool and Skill details', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('opens complete Tool metadata and Markdown Skill instructions', async () => {
    vi.stubGlobal('fetch', vi.fn(async (input: string | URL | Request) => {
      const url = String(input)
      if (url === '/api/tools') return response([{
        name: 'inspect_eeg_bundle',
        description: '完整工具说明',
        input_schema: { type: 'object', properties: { file_id: { type: 'string', description: '上传文件 ID' } } },
        output_schema: { type: 'object', properties: { channel_count: { type: 'integer', description: '通道数' } } },
        permission_level: 'configurable',
        required_skill: 'eeglab-dataset-inspection',
        always_confirm: true,
        required_successful_tool: null,
        timeout_seconds: 30,
      }])
      if (url === '/api/skills') return response([{
        name: 'eeglab-dataset-inspection',
        description: '只读检查',
        allowed_tools: ['inspect_eeg_bundle'],
      }])
      if (url === '/api/skills/eeglab-dataset-inspection') return response({
        name: 'eeglab-dataset-inspection',
        description: '只读检查',
        allowed_tools: ['inspect_eeg_bundle'],
        instructions: '# 边界\n\n不得修改源文件。',
      })
      if (url === '/api/capabilities') return response([])
      if (url === '/api/model-profiles') return response({
        active_profile_id: null,
        runtime: { provider: 'mock', model: 'mock', configured: true },
        profiles: [],
      })
      if (url === '/api/system/matlab') return response({})
      if (url === '/api/rag/status') return response({ enabled: false, transport: 'local', ready: false, detail: 'disabled' })
      throw new Error(`unexpected request: ${url}`)
    }))

    const user = userEvent.setup()
    render(<ToolsPage />)
    const toolCard = (await screen.findAllByText('EEG 数据包检查'))
      .find(element => element.tagName === 'H3')?.closest('button')
    expect(toolCard).not.toBeNull()
    await user.click(toolCard!)
    expect(await screen.findByRole('dialog', { name: 'EEG 数据包检查' })).toBeInTheDocument()
    expect(screen.getByText('file_id')).toBeInTheDocument()
    expect(screen.getByText('每次确认')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: '关闭' }))

    const skillCard = screen.getAllByText('EEGLAB 数据集检查')
      .find(element => element.tagName === 'H3')?.closest('button')
    expect(skillCard).not.toBeNull()
    await user.click(skillCard!)
    expect(await screen.findByRole('dialog', { name: 'EEGLAB 数据集检查' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: '边界' })).toBeInTheDocument()
    expect(screen.getByText('不得修改源文件。')).toBeInTheDocument()
  })

  it('renders legacy model profiles that omit verification fields', async () => {
    vi.stubGlobal('fetch', vi.fn(async (input: string | URL | Request) => {
      const url = String(input)
      if (url === '/api/tools' || url === '/api/skills' || url === '/api/capabilities') {
        return response([])
      }
      if (url === '/api/model-profiles') return response({
        active_profile_id: 'legacy',
        runtime: {
          provider: 'openai_compatible',
          model: 'deepseek-v4-pro',
          configured: true,
          has_api_key: true,
        },
        profiles: [{
          profile_id: 'legacy',
          name: '旧配置',
          base_url: 'https://example.test/v1',
          model: 'deepseek-v4-pro',
          has_api_key: true,
          temperature: 0.2,
          max_tokens: 8000,
          timeout_seconds: 60,
          retries: 3,
          input_modalities: ['text'],
          is_active: true,
          created_at: '2026-01-01T00:00:00Z',
          updated_at: '2026-01-01T00:00:00Z',
        }],
      })
      if (url === '/api/system/matlab') return response({})
      if (url === '/api/rag/status') return response({ enabled: false, transport: 'local', ready: false, detail: 'disabled' })
      throw new Error(`unexpected request: ${url}`)
    }))

    render(<ToolsPage />)

    expect(await screen.findByRole('heading', { name: '旧配置', level: 3 })).toBeInTheDocument()
    expect(screen.getByText('尚未测试')).toBeInTheDocument()
  })
})

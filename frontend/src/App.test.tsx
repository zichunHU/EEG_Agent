import { render, screen } from '@testing-library/react'
import { MemoryRouter, Outlet } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'

vi.mock('./components/AppLayout', () => ({
  default: () => <main><Outlet /></main>,
}))
vi.mock('./pages/RunWorkspacePage', () => ({
  default: () => <h1>Human-in-the-loop Run Workspace</h1>,
}))

import App from './App'

describe('App routes', () => {
  it('opens the interactive Run workspace instead of redirecting a Run to analysis', () => {
    render(
      <MemoryRouter initialEntries={['/runs/run_123']}>
        <App />
      </MemoryRouter>,
    )

    expect(screen.getByRole('heading', {
      name: 'Human-in-the-loop Run Workspace',
    })).toBeInTheDocument()
  })
})

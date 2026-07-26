import { beforeEach, describe, expect, it, vi } from 'vitest'
import {
  clearCurrentRun,
  reconcileCurrentRunAfterDeletion,
  setCurrentRun,
} from './currentRun'

describe('current Run coordination', () => {
  beforeEach(() => {
    localStorage.clear()
    vi.restoreAllMocks()
  })

  it('selects the newest remaining Run and clears a deleted dataset cache', () => {
    setCurrentRun('run_deleted', { runId: 'run_deleted', name: 'old.vhdr' })
    const event = vi.fn()
    window.addEventListener('eeg-current-run-changed', event)

    const selected = reconcileCurrentRunAfterDeletion(
      ['run_deleted'],
      [
        { run_id: 'run_older', created_at: '2026-01-01T00:00:00Z' },
        { run_id: 'run_newest', created_at: '2026-02-01T00:00:00Z' },
      ],
    )

    expect(selected).toBe('run_newest')
    expect(localStorage.getItem('eeg-current-run-id')).toBe('run_newest')
    expect(localStorage.getItem('eeg-current-dataset')).toBeNull()
    expect(event).toHaveBeenCalled()
  })

  it('clears both keys when no history remains', () => {
    setCurrentRun('run_deleted', { runId: 'run_deleted' })
    reconcileCurrentRunAfterDeletion(['run_deleted'], [])
    expect(localStorage.getItem('eeg-current-run-id')).toBeNull()
    expect(localStorage.getItem('eeg-current-dataset')).toBeNull()
    clearCurrentRun()
  })
})

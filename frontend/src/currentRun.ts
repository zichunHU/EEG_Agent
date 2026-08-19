export const CURRENT_RUN_KEY = 'eeg-current-run-id'
export const CURRENT_DATASET_KEY = 'eeg-current-dataset'
export const CURRENT_RUN_EVENT = 'eeg-current-run-changed'

interface StoredDataset {
  runId: string
}

interface RunSummary {
  run_id: string
  created_at: string
}

function emitCurrentRunChanged() {
  window.dispatchEvent(new CustomEvent(CURRENT_RUN_EVENT))
}

export function readCurrentRunId() {
  return localStorage.getItem(CURRENT_RUN_KEY) ?? ''
}

export function readCurrentDataset<T extends StoredDataset>() {
  try {
    return JSON.parse(localStorage.getItem(CURRENT_DATASET_KEY) ?? 'null') as T | null
  } catch {
    return null
  }
}

export function setCurrentRun<T extends StoredDataset>(runId: string, dataset?: T) {
  localStorage.setItem(CURRENT_RUN_KEY, runId)
  if (dataset) {
    localStorage.setItem(CURRENT_DATASET_KEY, JSON.stringify(dataset))
  } else {
    const currentDataset = readCurrentDataset()
    if (currentDataset && currentDataset.runId !== runId) {
      localStorage.removeItem(CURRENT_DATASET_KEY)
    }
  }
  emitCurrentRunChanged()
}

export function clearCurrentRun() {
  localStorage.removeItem(CURRENT_RUN_KEY)
  localStorage.removeItem(CURRENT_DATASET_KEY)
  emitCurrentRunChanged()
}

export function subscribeCurrentRun(listener: () => void) {
  const onStorage = (event: StorageEvent) => {
    if (event.key === CURRENT_RUN_KEY || event.key === CURRENT_DATASET_KEY) listener()
  }
  window.addEventListener(CURRENT_RUN_EVENT, listener)
  window.addEventListener('storage', onStorage)
  return () => {
    window.removeEventListener(CURRENT_RUN_EVENT, listener)
    window.removeEventListener('storage', onStorage)
  }
}

export function reconcileCurrentRunAfterDeletion(
  deletedRunIds: string[],
  remainingRuns: RunSummary[],
) {
  const currentRunId = readCurrentRunId()
  if (!currentRunId || !deletedRunIds.includes(currentRunId)) return currentRunId
  const newest = [...remainingRuns].sort(
    (left, right) => Date.parse(right.created_at) - Date.parse(left.created_at),
  )[0]
  if (!newest) {
    clearCurrentRun()
    return ''
  }
  setCurrentRun(newest.run_id)
  return newest.run_id
}

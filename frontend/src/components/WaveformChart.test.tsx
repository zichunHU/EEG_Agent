import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import WaveformChart from './WaveformChart'

describe('WaveformChart', () => {
  it('uses an independent robust scale and unit for every mixed channel', () => {
    const { container } = render(<WaveformChart
      channelNames={['Fz', 'x_dir']}
      channelUnits={['µV', 'mg']}
      data={[
        [-10, -5, 0, 5, 10],
        [-1000, -500, 0, 500, 1000],
      ]}
    />)

    expect(screen.getAllByText(/±10 µV/)).not.toHaveLength(0)
    expect(screen.getAllByText(/±1000 mg/)).not.toHaveLength(0)
    const paths = [...container.querySelectorAll('path.wave-path')]
    expect(paths).toHaveLength(2)
    expect(paths[0].getAttribute('d')).not.toBe('')
    expect(paths[1].getAttribute('d')).not.toBe('')
    expect(paths[0].getAttribute('d')).toContain('8.00')
    expect(paths[1].getAttribute('d')).toContain('54.00')
  })
})

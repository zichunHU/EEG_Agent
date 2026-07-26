import { useMemo } from 'react'

interface WaveformChartProps {
  mode?: 'raw' | 'filtered'
  channelNames?: string[]
  channelUnits?: string[]
  data?: Array<Array<number | null>>
  start?: number
  end?: number
  amplitudeZoom?: number
  loading?: boolean
  error?: string
}

interface DisplayPoint {
  index: number
  value: number
}

function finiteValues(values: Array<number | null>) {
  return values.filter((value): value is number => value !== null && Number.isFinite(value))
}

function percentile(values: number[], fraction: number) {
  if (!values.length) return 0
  const sorted = [...values].sort((left, right) => left - right)
  return sorted[Math.floor((sorted.length - 1) * fraction)]
}

function channelScale(values: Array<number | null>) {
  const finite = finiteValues(values)
  if (!finite.length) return { center: 0, amplitude: 1 }
  const stride = Math.max(1, Math.ceil(finite.length / 1200))
  const sample = finite.filter((_value, index) => index % stride === 0)
  const center = percentile(sample, .5)
  const amplitude = Math.max(Number.EPSILON, percentile(sample.map(value => Math.abs(value - center)), .98))
  return { center, amplitude }
}

function displayPoints(values: Array<number | null>, limit = 1800): DisplayPoint[] {
  if (values.length <= limit) {
    return values.flatMap((value, index) => value !== null && Number.isFinite(value) ? [{ index, value }] : [])
  }
  const bucketSize = Math.ceil(values.length / (limit / 2))
  const result: DisplayPoint[] = []
  for (let offset = 0; offset < values.length; offset += bucketSize) {
    const bucket: DisplayPoint[] = []
    for (let index = offset; index < Math.min(values.length, offset + bucketSize); index += 1) {
      const value = values[index]
      if (value !== null && Number.isFinite(value)) bucket.push({ index, value })
    }
    if (!bucket.length) continue
    const minimum = bucket.reduce((best, point) => point.value < best.value ? point : best)
    const maximum = bucket.reduce((best, point) => point.value > best.value ? point : best)
    result.push(...(minimum.index <= maximum.index ? [minimum, maximum] : [maximum, minimum]))
  }
  return result
}

function signalPath(
  values: Array<number | null>,
  baseline: number,
  center: number,
  amplitude: number,
  zoom: number,
) {
  const finite = finiteValues(values)
  if (!finite.length) return ''
  const xStart = 88
  const xWidth = 800
  return displayPoints(values).map((point, index) => {
    const x = xStart + (point.index / Math.max(1, values.length - 1)) * xWidth
    const y = baseline - ((point.value - center) / amplitude) * 17 * zoom
    return `${index === 0 ? 'M' : 'L'}${x.toFixed(2)},${y.toFixed(2)}`
  }).join(' ')
}

function timeLabel(value: number) {
  return `${Number(value.toFixed(3))} s`
}

export default function WaveformChart({
  mode = 'raw',
  channelNames = [],
  channelUnits = [],
  data = [],
  start = 0,
  end = 10,
  amplitudeZoom = 1,
  loading = false,
  error = '',
}: WaveformChartProps) {
  const scales = useMemo(() => data.map(channelScale), [data])

  const message = loading ? '正在读取真实 EEG 数据…' : error || (!data.length ? '请先上传并解析 EEG 数据' : '')
  const chartHeight = message ? 280 : Math.max(280, channelNames.length * 46 + 42)
  return <div className="wave-stage eeg-wave-scroll">
    <svg viewBox={`0 0 900 ${chartHeight}`} preserveAspectRatio="none" role="img" aria-label="真实 EEG 波形" style={{ height: chartHeight }}>
      {message ? <text className="wave-empty-label" x="450" y="140" textAnchor="middle">{message}</text> : channelNames.map((name, channel) => {
        const baseline = 25 + channel * 46
        const scale = scales[channel] ?? { center: 0, amplitude: 1 }
        const unit = channelUnits[channel] ?? 'a.u.'
        return <g key={`${name}-${channel}`}>
          <title>{name} · ±{Number((scale.amplitude / amplitudeZoom).toFixed(3))} {unit}</title>
          <text className="wave-label channel-label" x="12" y={baseline + 3}>{name}</text>
          <text className="wave-label channel-scale-label" x="720" y={baseline - 7}>
            ±{Number((scale.amplitude / amplitudeZoom).toFixed(3))} {unit}
          </text>
          <line className="channel-baseline" x1="88" y1={baseline} x2="888" y2={baseline} />
          <path className={`wave-path ${mode}`} d={signalPath(data[channel] ?? [], baseline, scale.center, scale.amplitude, amplitudeZoom)} />
        </g>
      })}
      {!message && <>
        <line className="axis-line" x1="88" y1={chartHeight - 22} x2="888" y2={chartHeight - 22} />
        <text className="wave-label" x="88" y={chartHeight - 7}>{timeLabel(start)}</text>
        <text className="wave-label" x="470" y={chartHeight - 7}>{timeLabel((start + end) / 2)}</text>
        <text className="wave-label" x="850" y={chartHeight - 7}>{timeLabel(end)}</text>
      </>}
    </svg>
  </div>
}

import { useEffect, useRef, useState, type ReactNode } from 'react'
import type { Data, Layout } from 'plotly.js'

const colors = ['#4dd9ab', '#75a5ff', '#f8b975', '#c795ff', '#fa8eaa']
export function Chart({ data, layout, label }: { data: Data[]; layout?: Partial<Layout>; label: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const [error, setError] = useState(false)
  const [visible, setVisible] = useState(false)
  useEffect(() => {
    const element = ref.current
    if (!element) return
    if (typeof IntersectionObserver === 'undefined') {
      setVisible(true)
      return
    }
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        setVisible(true)
        observer.disconnect()
      }
    }, { rootMargin: '200px' })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  useEffect(() => {
    const element = ref.current
    if (!element || !visible) return
    let active = true
    let cleanup: (() => void) | undefined
    void import('./plotly').then(({ default: plotly }) => {
      if (!active) return
      const axis = { gridcolor: '#273744', zeroline: false, automargin: true }
      const render = plotly.react(element, data, {
        height: 280, autosize: true, margin: { t: 16, l: 48, r: 16, b: 48 },
        paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
        font: { color: '#aebdca', family: 'system-ui', size: 12 },
        colorway: colors, legend: { orientation: 'h', y: -0.23 },
        ...layout, xaxis: { ...axis, ...layout?.xaxis }, yaxis: { ...axis, ...layout?.yaxis },
      }, { responsive: true, displayModeBar: false, displaylogo: false })
      const observer = new ResizeObserver(() => {
        if (element.clientWidth) void plotly.Plots.resize(element)
      })
      observer.observe(element)
      cleanup = () => { observer.disconnect(); plotly.purge(element) }
      return render
    }).catch(() => { if (active) setError(true) })
    return () => { active = false; cleanup?.() }
  }, [data, layout, visible])
  return <>
    {error ? <p className="message error" role="status">The chart could not be displayed. Its data is available below.</p> :
      <div className="chart" role="group" aria-label={label} ref={ref} />}
    <details className="chart-data">
      <summary>Chart data</summary>
      <div className="table-wrap" tabIndex={0} role="region" aria-label={`${label} data`}>
        <table aria-label={label}>
          <thead><tr><th scope="col">Series</th><th scope="col">Category</th><th scope="col">Value</th></tr></thead>
          <tbody>{data.flatMap((trace, series) => {
            const { x, y, name } = trace as { x?: ArrayLike<unknown>; y?: ArrayLike<unknown>; name?: string }
            return Array.from<unknown, ReactNode>(y ?? [], (value, index) => <tr key={`${series}-${index}`}>
              <td>{name ?? label}</td><td>{String(x?.[index] ?? index + 1)}</td>
              <td>{value == null ? 'Unavailable' : typeof value === 'number'
                ? value.toLocaleString(undefined, { maximumFractionDigits: 4 }) : String(value)}</td>
            </tr>)
          })}</tbody>
        </table>
      </div>
    </details>
  </>
}

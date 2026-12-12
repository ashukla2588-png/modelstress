import type { ReactNode } from 'react'
import { CircleAlert, LoaderCircle } from 'lucide-react'

export const categories = ['object_counting', 'spatial_reasoning', 'chart_interpretation', 'text_recognition', 'pattern_recognition']
export const transformations = ['clean', 'blur', 'noise', 'brightness', 'resolution', 'jpeg']
export const featureNames = ['laplacian_variance', 'mean_brightness', 'contrast_std', 'noise_mad',
  'edge_density', 'entropy_bits', 'width', 'height',
  ...['red', 'green', 'blue'].flatMap(channel => Array.from({ length: 8 }, (_, index) => `${channel}_bin_${index}`))]
export const title = (value: string) => value.replaceAll('_', ' ').replace(/^./, first => first.toUpperCase())
export const number = (value: number | null | undefined, decimals = 0) =>
  value == null ? '—' : value.toLocaleString(undefined, { maximumFractionDigits: decimals })
export const percent = (value: number | null) => value == null ? '—' : `${number(value * 100, 1)}%`
export const level = (value: number) => value === 0 ? 'Original' : `Level ${value}`
export const EXPANDED = 'blur-phase6-results'
const names: Record<string, string> = {
  [EXPANDED]: 'Expanded blur study',
  'openrouter-nemotron-nano-omni': 'Nemotron pilot · 512 tokens',
  'openrouter-nemotron-nano-omni-2048': 'Nemotron pilot · 2,048 tokens',
  'openrouter': 'Free-router pilot',
  'openrouter-gemma-4-31b': 'Gemma pilot',
  'openrouter-muse-ember-1.1': 'Muse Ember pilot',
  'mock': 'Mock pilot',
  'mock-cached': 'Mock cache check',
}
export const runName = (id: string) => names[id] ?? id

export function Header({ label, heading, children }: { label: string; heading: string; children: ReactNode }) {
  return <header className="page-title"><p className="eyebrow">{label}</p><h1>{heading}</h1><p>{children}</p></header>
}
export function Panel({ heading, subtitle, action, children }: { heading: string; subtitle?: string; action?: ReactNode; children: ReactNode }) {
  return <section className="panel"><div className="panel-heading"><div><h2>{heading}</h2>{subtitle && <p>{subtitle}</p>}</div>{action}</div>{children}</section>
}
export function Badge({ status }: { status: string }) {
  return <span className={`badge badge-${status}`}>{title(status)}</span>
}
export function State({ value, empty, children }: {
  value: { error?: string; loading: boolean; retry: () => void }; empty?: string; children?: ReactNode
}) {
  if (value.loading) return <p className="message" role="status"><LoaderCircle size={17} className="animate-spin" /> Loading data…</p>
  if (value.error) return <div className="message error" role="alert"><CircleAlert size={18} /><span>{value.error}</span><button onClick={value.retry}>Try again</button></div>
  return empty ? <p className="message">{empty}</p> : <>{children}</>
}
export function Filter({ label, value, change, options, placeholder }: {
  label: string; value: string; change: (value: string) => void; options: { value: string; label: string }[]; placeholder?: string
}) {
  return <label className="filter"><span>{label}</span><select value={value} onChange={event => change(event.target.value)}>
    {placeholder && <option value="">{placeholder}</option>}
    {options.map(item => <option key={item.value} value={item.value}>{item.label}</option>)}
  </select></label>
}
export const options = (values: string[]) => values.map(value => ({ value, label: title(value) }))
export function Pagination({ total, offset, limit, change }: { total: number; offset: number; limit: number; change: (value: number) => void }) {
  if (total === 0) return null
  return <nav aria-label="Results pages" className="pagination">
    <span>{number(offset + 1)}–{number(Math.min(total, offset + limit))} of {number(total)}</span>
    <div><button disabled={!offset} onClick={() => change(Math.max(0, offset - limit))}>Previous</button>
    <button disabled={offset + limit >= total} onClick={() => change(offset + limit)}>Next</button></div>
  </nav>
}

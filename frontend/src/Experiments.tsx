import { useState } from 'react'
import { endpoint, useApi, type Evaluation, type Experiment, type Page } from './api'
import { Badge, categories, EXPANDED, Filter, Header, number, options, Pagination, Panel, runName, State, transformations } from './ui'

export function Experiments() {
  const inventory = useApi<Page<Experiment>>(endpoint('/experiments', { limit: 100 }))
  const modelInventory = useApi<string[]>(endpoint('/analysis/models'))
  const [model, setModel] = useState('')
  const [budget, setBudget] = useState('')
  const [category, setCategory] = useState('')
  const [transformation, setTransformation] = useState('')
  const [status, setStatus] = useState('')
  const [id, setId] = useState(EXPANDED)
  const [offset, setOffset] = useState(0)
  const [runOffset, setRunOffset] = useState(0)
  const runs = useApi<Page<Experiment>>(endpoint('/experiments', { model, budget, limit: 10, offset: runOffset }))
  const current = runs.data?.items.find(run => run.id === id) ?? runs.data?.items[0]
  const results = useApi<Page<Evaluation>>(current ? endpoint(`/experiments/${current.id}/results`, {
    category, transformation, status, model, offset, limit: 15,
  }) : null)
  const models = modelInventory.data ?? []
  const budgets = [...new Set(inventory.data?.items.flatMap(run => run.max_output_tokens ? [run.max_output_tokens] : []))].sort((a, b) => a - b)
  return <>
    <Header label="Evaluation" heading="Experiment Explorer">Browse saved runs, inspect answers, and distinguish model outcomes from operational failures.</Header>
    <State value={inventory} /><State value={modelInventory} />
    <div className="filterbar">
      <Filter label="Model" value={model} change={value => { setModel(value); setOffset(0); setRunOffset(0) }} options={models.map(value => ({ value, label: value }))} placeholder="All models" />
      <Filter label="Output budget" value={budget} change={value => { setBudget(value); setOffset(0); setRunOffset(0) }} options={budgets.map(value => ({ value: String(value), label: `${number(value)} tokens` }))} placeholder="All budgets" />
    </div>
    <Panel heading="Experiments">
      <State value={runs} empty={runs.data?.total === 0 ? 'No experiments match these filters.' : undefined}>
        <div className="run-list">{runs.data?.items.map(run => <button key={run.id} aria-pressed={current?.id === run.id} onClick={() => { setId(run.id); setOffset(0) }}>
          <strong>{runName(run.id)}</strong><span>{run.provider} · {run.progress.completed}/{run.progress.planned} completed</span>
        </button>)}</div>
        {runs.data && <Pagination {...runs.data} change={value => { setRunOffset(value); setOffset(0) }} />}
      </State>
    </Panel>
    {current && <Panel heading={runName(current.id)} subtitle={current.requested_model ?? current.provider}>
      <div className="run-summary"><span><strong>{current.progress.completed}</strong> completed</span><span><strong>{current.progress.pending}</strong> pending</span>
        <span><strong>{current.progress.rate_limited}</strong> rate-limited</span><span><strong>{current.progress.api_errors}</strong> API errors</span></div>
      <div className="filterbar inline">
        <Filter label="Task category" value={category} change={value => { setCategory(value); setOffset(0) }} options={options(categories)} placeholder="All categories" />
        <Filter label="Degradation" value={transformation} change={value => { setTransformation(value); setOffset(0) }} options={options(transformations)} placeholder="All techniques" />
        <Filter label="Response status" value={status} change={value => { setStatus(value); setOffset(0) }} options={options(['correct', 'incorrect', 'abstention', 'empty_response', 'pending', 'rate_limited', 'api_error'])} placeholder="All statuses" />
      </div>
      <State value={results} empty={results.data?.total === 0 ? 'No evaluations match these filters.' : undefined}>
        {results.data && <><div className="table-wrap" tabIndex={0} role="region" aria-label="Evaluation results table"><table><thead><tr><th scope="col">Case / model</th><th scope="col">Expected</th><th scope="col">Actual</th><th scope="col">Latency</th><th scope="col">Reasoning</th><th scope="col">Status</th></tr></thead>
          <tbody>{results.data.items.map(row => <tr key={row.case_id}><td>{row.case_id}{row.model && <small className="block text-slate-400">{row.model}</small>}</td><td>{row.expected_answer ?? '—'}</td><td>{row.answer ?? '—'}</td>
            <td>{row.response_time_seconds == null ? '—' : `${number(row.response_time_seconds, 2)} s`}</td><td>{number(row.reasoning_tokens)}</td><td><Badge status={row.status} /></td></tr>)}</tbody></table></div>
          <Pagination {...results.data} change={setOffset} /></>}
      </State>
    </Panel>}
  </>
}

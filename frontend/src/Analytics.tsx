import { useState } from 'react'
import { endpoint, useApi, type Accuracy, type Budget, type Experiment, type Page, type Paired } from './api'
import { Chart } from './charts'
import { Badge, categories, EXPANDED, Filter, Header, level, number, options, Panel, runName, State } from './ui'

const failures = [
  { key: 'incorrect', name: 'Incorrect' }, { key: 'abstentions', name: 'Abstentions' },
  { key: 'empty_responses', name: 'Empty responses' }, { key: 'api_errors', name: 'API errors' },
  { key: 'rate_limited', name: 'Rate-limited' }, { key: 'pending', name: 'Pending' },
] as const

export function Analytics() {
  const [id, setId] = useState(EXPANDED)
  const [category, setCategory] = useState('')
  const experiments = useApi<Page<Experiment>>(endpoint('/experiments', { provider: 'openrouter', limit: 100 }))
  const run = experiments.data?.items.find(item => item.id === id) ?? experiments.data?.items[0]
  const accuracy = useApi<Accuracy[]>(run ? endpoint(`/experiments/${run.id}/accuracy`, { category }) : null)
  const budgets = useApi<Budget[]>(endpoint('/analysis/token-budgets'))
  const paired = useApi<Paired[]>(endpoint('/analysis/token-budgets/paired'))
  const rows = accuracy.data?.filter(row => row.planned > 0) ?? []
  const budgetLabels = budgets.data?.map(row => `${number(row.max_output_tokens)} tokens`) ?? []
  const budgetEmpty = budgets.data?.length === 0 ? 'No controlled pilots imported.' : undefined
  return <>
    <Header label="Research" heading="Research Analytics">Explore robustness, output budget trade-offs, and uncertainty across saved experiments.</Header>
    <State value={experiments} empty={experiments.data?.total === 0 ? 'No real-model experiments imported.' : undefined} />
    {run && <><div className="filterbar">
      <Filter label="Experiment" value={run.id} change={setId} options={experiments.data!.items.map(item => ({ value: item.id, label: runName(item.id) }))} />
      <Filter label="Task category" value={category} change={setCategory} options={options(categories)} placeholder="All categories" />
      <Badge status={run.progress.completed === run.progress.planned ? 'completed' : 'interim'} />
    </div>
    <div className="two-columns">
      <Panel heading="Accuracy by blur severity" subtitle="Observed responses · 95% source-level bootstrap intervals">
        <State value={accuracy} empty={accuracy.data && !rows.some(row => row.completed) ? 'No observed outcomes for this selection.' : undefined}>
          {rows.some(row => row.completed) && <Chart label="Accuracy and confidence intervals by blur level"
            data={[{ type: 'scatter', mode: 'lines+markers', x: rows.map(row => level(row.severity)), y: rows.map(row => row.accuracy),
              customdata: rows.map(row => [row.correct, row.completed]), hovertemplate: '%{x}: %{y:.1%}<br>%{customdata[0]} / %{customdata[1]} correct<extra></extra>',
              error_y: { type: 'data', symmetric: false,
                array: rows.map(row => row.accuracy_hi == null ? 0 : row.accuracy_hi - (row.accuracy ?? 0)),
                arrayminus: rows.map(row => row.accuracy_lo == null ? 0 : (row.accuracy ?? 0) - row.accuracy_lo) } }]}
            layout={{ yaxis: { tickformat: '.0%', range: [0, 1.08] } }} />}
        </State>
      </Panel>
      <Panel heading="Failure and coverage distribution" subtitle="Operational and unobserved cases shown separately">
        <State value={accuracy} empty={accuracy.data && !rows.length ? 'No cases planned for this selection.' : undefined}>
          {rows.length > 0 && <Chart label="Outcomes and remaining cases by blur level" data={failures.map(({ key, name }) => ({
            type: 'bar', name, x: rows.map(row => level(row.severity)), y: rows.map(row => row[key]),
          }))} layout={{ barmode: 'stack', yaxis: { title: { text: 'Cases' } }, colorway: ['#fa8eaa', '#f8b975', '#b895f4', '#ff7373', '#75a5ff', '#526574'] }} />}
        </State>
      </Panel>
    </div></>}
    <div className="two-columns">
      <Panel heading="Accuracy by output budget" subtitle="Completed fixed-model pilots">
        <State value={budgets} empty={budgetEmpty}>{budgetLabels.length > 0 && <Chart label="Original and strongest blur accuracy by output budget"
          data={[0, 4].map(severity => ({ type: 'bar', name: level(severity), x: budgetLabels,
            y: budgets.data!.map(row => row.by_severity.find(item => item.severity === severity)?.accuracy ?? null) }))}
          layout={{ barmode: 'group', yaxis: { tickformat: '.0%', range: [0, 1.05] } }} />}</State>
      </Panel>
      <Panel heading="Response latency" subtitle="Mean seconds per observed response in each pilot">
        <State value={budgets} empty={budgetEmpty}>{budgetLabels.length > 0 && <Chart label="Mean response latency by token budget"
          data={[{ type: 'bar', x: budgetLabels, y: budgets.data!.map(row => row.usage.response_time_seconds.mean) }]}
          layout={{ yaxis: { title: { text: 'Seconds' } } }} />}</State>
      </Panel>
      <Panel heading="Token consumption" subtitle="Reasoning is included in completion tokens · missing measurements stay blank">
        <State value={budgets} empty={budgetEmpty}>{budgetLabels.length > 0 && <Chart label="Mean completion and reasoning tokens by output budget"
          data={[
            { type: 'bar', name: 'Completion', x: budgetLabels, y: budgets.data!.map(row => row.usage.completion_tokens.mean) },
            { type: 'bar', name: 'Reasoning', x: budgetLabels, y: budgets.data!.map(row => row.usage.reasoning_tokens.mean) },
          ]} layout={{ barmode: 'group', yaxis: { title: { text: 'Tokens' } } }} />}</State>
      </Panel>
      <Panel heading="Paired pilot inference" subtitle="Higher versus lower cap on the same source images">
        <State value={paired} empty={paired.data?.length === 0 ? 'No matched pilot responses.' : undefined}>
          <ul className="findings">{paired.data?.map(row => <li key={row.severity}>
            <strong>{level(row.severity)} · {number(row.effect_pp, 1)} pp</strong>
            <p>{number(row.pairs)} matched sources · {number(row.gains)} improved · {number(row.losses)} worsened</p>
            <p>95% CI {number(row.ci_low_pp, 1)} to {number(row.ci_high_pp, 1)} pp · McNemar p = {number(row.exact_mcnemar_p, 3)}</p>
          </li>)}</ul>
          <p className="muted">These exploratory tests use a small development sample. Interim severity coverage may differ across levels.</p>
        </State>
      </Panel>
    </div>
  </>
}

import { Activity, CircleDollarSign, Database, FlaskConical, Microscope } from 'lucide-react'
import { endpoint, useApi, type Budget, type Coverage, type Experiment, type Page, type Paired } from './api'
import { Chart } from './charts'
import { Badge, EXPANDED, Header, Panel, State, level, number, percent, runName } from './ui'

export function Overview() {
  const coverage = useApi<Coverage>(endpoint('/dataset/coverage'))
  const experiments = useApi<Page<Experiment>>(endpoint('/experiments', { limit: 100 }))
  const budgets = useApi<Budget[]>(endpoint('/analysis/token-budgets'))
  const paired = useApi<Paired[]>(endpoint('/analysis/token-budgets/paired'))
  const current = experiments.data?.items.find(run => run.id === EXPANDED)
  const progress = current?.progress
  const spending = experiments.data?.items.filter(run => run.provider !== 'mock' && run.spending_usd != null)
  const totalCost = spending?.length ? spending.reduce((sum, run) => sum + (run.spending_usd ?? 0), 0) : null
  const completion = progress?.planned ? progress.completed / progress.planned : 0
  const observed = progress?.completed ? progress.correct / progress.completed : null
  const severe = paired.data?.find(item => item.severity === 4)
  return <>
    <Header label="Research dashboard" heading="Overview">Measure how image degradation affects vision-language model accuracy.</Header>
    <section className="hero">
      <div className="hero-copy"><span className="hero-icon"><Microscope size={24} /></span>
        <h2>How robust is visual reasoning?</h2>
        <p>ModelStress compares clean and degraded versions of the same image to isolate where vision models lose accuracy, abstain, or exhaust their output budget.</p>
        <a className="primary" href="#analytics">Explore research analytics</a>
      </div>
      <div className="hero-progress"><span className="ring" style={{ background: `conic-gradient(var(--accent) ${completion * 360}deg, #2c4046 0deg)` }}>
        <span>{progress ? percent(completion) : '—'}</span>
      </span><div><strong>Expanded blur study</strong><p>{progress ? `${number(progress.completed)} of ${number(progress.planned)} evaluations completed` : 'Progress appears after import.'}</p>
        {progress && <Badge status={progress.rate_limited ? 'rate_limited' : progress.completed === progress.planned ? 'completed' : 'in_progress'} />}
      </div></div>
    </section>
    <div className="metric-grid">
      {[
        { icon: Database, label: 'Dataset images', value: number(coverage.data?.total), note: coverage.data ? `${number(coverage.data.development)} accessible development images` : 'Development and research holdout' },
        { icon: FlaskConical, label: 'Imported experiments', value: number(experiments.data?.total), note: 'Research runs and mock checks' },
        { icon: Activity, label: 'Observed accuracy', value: percent(observed), note: 'Expanded study · observed responses' },
        { icon: CircleDollarSign, label: 'Recorded API spending', value: totalCost == null ? '—' : `$${totalCost.toFixed(2)}`, note: 'Across imported real-model runs' },
      ].map(({ icon: Icon, label, value, note }) => <section className="metric" key={label}>
        <div><span>{label}</span><Icon size={19} /></div><strong>{value}</strong><p>{note}</p>
      </section>)}
    </div>
    <State value={coverage} /><State value={experiments} />
    <div className="two-columns">
      <Panel heading="Pilot accuracy by image condition" subtitle="Matched originals and blurred versions at each token cap">
        <State value={budgets} empty={budgets.data?.length === 0 ? 'No controlled pilots imported.' : undefined}>
          {budgets.data && <Chart label="Pilot accuracy by token cap and severity" data={[0, 4].map(severity => ({
            type: 'bar', name: level(severity), x: budgets.data!.map(item => `${number(item.max_output_tokens)} tokens`),
            y: budgets.data!.map(item => item.by_severity.find(row => row.severity === severity)?.accuracy ?? null),
          }))} layout={{ yaxis: { tickformat: '.0%', range: [0, 1.05] }, barmode: 'group' }} />}
        </State>
      </Panel>
      <Panel heading="Key findings" subtitle="Paired pilot comparison and expanded checkpoint">
        <State value={paired}>
          <ul className="findings">
            {severe?.effect_pp != null && <li><strong>{number(severe.effect_pp, 1)} percentage points</strong><p>Observed change at strongest blur with the larger token budget. Exact paired test p = {number(severe.exact_mcnemar_p, 3)}.</p></li>}
            {progress && <li><strong>{number(progress.abstentions)} {progress.abstentions === 1 ? "abstention" : "abstentions"} · {number(progress.empty_responses)} {progress.empty_responses === 1 ? "empty response" : "empty responses"}</strong><p>Observed in {runName(EXPANDED).toLowerCase()}. Pending and rate-limited cases are excluded from accuracy.</p></li>}
            {(!severe && !progress) && <li>No research outcomes imported yet.</li>}
          </ul>
        </State>
        <div className="callout"><strong>Research limitations</strong><p>Synthetic tasks and a small paired pilot limit generalization. Expanded-study coverage can differ across severities while the run is incomplete.</p></div>
      </Panel>
    </div>
  </>
}

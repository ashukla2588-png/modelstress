import { useState } from 'react'
import { endpoint, useApi, type Histogram, type Readiness } from './api'
import { Chart } from './charts'
import { categories, featureNames, Filter, Header, number, options, Panel, State, title, transformations } from './ui'

export function Insights() {
  const readiness = useApi<Readiness>(endpoint('/analysis/training-readiness'))
  const [feature, setFeature] = useState('laplacian_variance')
  const [transformation, setTransformation] = useState('')
  const [category, setCategory] = useState('')
  const histogram = useApi<Histogram>(endpoint(`/analysis/features/${feature}`, { transformation, category }))
  return <>
    <Header label="Machine learning" heading="Machine Learning Insights">Audit pixel-derived features, label coverage, and source-grouped partitions before training.</Header>
    <State value={readiness}>{readiness.data && <>
      <div className="metric-grid three">
        <section className="metric"><div>Labeled observations</div><strong>{number(readiness.data.labeled_observations)}</strong><p>Observed uncached outcomes</p></section>
        <section className="metric"><div>Independent sources</div><strong>{number(readiness.data.unique_sources)}</strong><p>Variants and runs share a source</p></section>
        <section className="metric"><div>Predictor status</div><strong className="status-value">{readiness.data.predictor_trained ? 'Trained' : 'Untrained'}</strong><p>Research holdout {readiness.data.research_test_locked ? 'locked' : 'available'}</p></section>
      </div>
      <div className="two-columns">
        <Panel heading="Class balance" subtitle="Observed correct and non-correct answers">
          {Object.values(readiness.data.class_balance).some(Boolean) ? <Chart label="Training label class balance"
            data={[{ type: 'bar', x: Object.keys(readiness.data.class_balance).map(title), y: Object.values(readiness.data.class_balance) }]}
            layout={{ yaxis: { title: { text: 'Observations' } } }} /> : <p className="message">No usable evaluation labels.</p>}
        </Panel>
        <Panel heading="Source partitions" subtitle="All variants of a source stay together">
          <ul className="partition-list">{Object.entries(readiness.data.source_partitions).map(([key, value]) =>
            <li key={key}><span>{title(key)}</span><strong>{number(value)} sources</strong></li>)}</ul>
          {!readiness.data.predictor_trained && <div className="callout"><strong>Why training is deferred</strong><p>Variants are correlated and current labels cover a limited development cohort. More independent labeled sources and a blinded evaluation protocol are needed before training and validation.</p></div>}
        </Panel>
      </div>
    </>}</State>
    <Panel heading="Feature distributions" subtitle="Pixel measurements across accessible development images">
      <div className="filterbar inline">
        <Filter label="Pixel feature" value={feature} change={setFeature} options={options(featureNames)} />
        <Filter label="Task category" value={category} change={setCategory} options={options(categories)} placeholder="All categories" />
        <Filter label="Degradation" value={transformation} change={setTransformation} options={options(transformations)} placeholder="All techniques" />
      </div>
      <State value={histogram} empty={histogram.data?.count === 0 ? 'No feature measurements match these filters.' : undefined}>
        {!!histogram.data?.count && <Chart label={`${title(feature)} distribution`}
          data={[{ type: 'bar', x: histogram.data.counts.map((_, i) => (histogram.data!.edges[i] + histogram.data!.edges[i + 1]) / 2),
            y: histogram.data.counts, width: histogram.data.counts.map((_, i) => histogram.data!.edges[i + 1] - histogram.data!.edges[i]) }]}
          layout={{ xaxis: { title: { text: title(feature) } }, yaxis: { title: { text: 'Images' } }, bargap: 0.06 }} />}
      </State>
    </Panel>
  </>
}

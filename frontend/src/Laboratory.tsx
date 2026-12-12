import { useState } from 'react'
import { endpoint, imageUrl, useApi, type Evaluation, type ImageRecord, type Page } from './api'
import { Badge, categories, Filter, Header, level, number, options, Pagination, Panel, runName, State, title, transformations } from './ui'

const pageSize = 12
export function Laboratory() {
  const [category, setCategory] = useState('')
  const [transformation, setTransformation] = useState('blur')
  const [severity, setSeverity] = useState('4')
  const [offset, setOffset] = useState(0)
  const [selected, setSelected] = useState<string | null>(null)
  const images = useApi<Page<ImageRecord>>(endpoint('/dataset', { category, transformation, severity, offset, limit: pageSize }))
  const image = images.data?.items.find(item => item.id === selected) ?? images.data?.items[0]
  const original = useApi<Page<ImageRecord>>(image && image.severity !== 0
    ? endpoint('/dataset', { original_id: image.original_id, transformation: 'clean', limit: 1 }) : null)
  const measured = useApi<Record<string, number>>(image ? endpoint(`/dataset/${image.id}/features`) : null)
  const [outcomeOffset, setOutcomeOffset] = useState(0)
  const outcomes = useApi<Page<Evaluation>>(image ? endpoint(`/dataset/${image.id}/outcomes`, { limit: 10, offset: outcomeOffset }) : null)
  const clean = image?.severity === 0 ? image : original.data?.items[0]
  function reset(action: (value: string) => void, value: string) {
    action(value); setOffset(0); setSelected(null); setOutcomeOffset(0)
  }
  return <>
    <Header label="Dataset" heading="Image Laboratory">Inspect development images, compare degradations, and review measurements and recorded outcomes.</Header>
    <div className="filterbar">
      <Filter label="Task category" value={category} change={value => reset(setCategory, value)} options={options(categories)} placeholder="All categories" />
      <Filter label="Degradation" value={transformation} change={value => { reset(setTransformation, value); setSeverity('') }} options={options(transformations)} placeholder="All techniques" />
      <Filter label="Severity" value={severity} change={value => reset(setSeverity, value)} options={[0, 1, 2, 3, 4].map(value => ({ value: String(value), label: level(value) }))} placeholder="All levels" />
    </div>
    <State value={images} empty={images.data?.total === 0 ? 'No development images match these filters.' : undefined}>
      {image && <div className="lab-layout">
        <Panel heading="Development gallery" subtitle={`${number(images.data?.total)} matching images`}>
          <div className="gallery">{images.data?.items.map(item => <button key={item.id} aria-pressed={image.id === item.id}
            onClick={() => { setSelected(item.id); setOutcomeOffset(0) }}>
            <img src={imageUrl(item.id)} alt={`${title(item.category)}, ${title(item.transformation)}, ${level(item.severity)}`} loading="lazy" />
            <span>{item.original_id.split('_').at(-1)} · {level(item.severity)}</span>
          </button>)}</div>
          {images.data && <Pagination {...images.data} change={value => { setOffset(value); setOutcomeOffset(0) }} />}
        </Panel>
        <div className="stack">
          <Panel heading="Image comparison" subtitle={image.original_id}>
            <div className="image-pair">
              <figure><figcaption>Original</figcaption>{clean
                ? <img src={imageUrl(clean.id)} alt="Matched original source image" />
                : <State value={original} empty={original.data ? 'Original image unavailable.' : undefined} />}</figure>
              <figure><figcaption>{title(image.transformation)} · {level(image.severity)}</figcaption>
                <img src={imageUrl(image.id)} alt="Selected image variant" /></figure>
            </div>
            <p className="question">{image.question}</p>
          </Panel>
          <Panel heading="Pixel-derived features" subtitle={measured.data ? `${Object.keys(measured.data).length} measurements` : undefined}>
            <State value={measured}>{measured.data && <dl className="feature-grid">{Object.entries(measured.data).map(([key, value]) =>
              <div key={key}><dt>{title(key)}</dt><dd>{number(value, 4)}</dd></div>)}</dl>}</State>
          </Panel>
          <Panel heading="Recorded evaluation outcomes">
            <State value={outcomes} empty={outcomes.data?.total === 0 ? 'No real-model outcomes recorded for this image.' : undefined}>
              {outcomes.data && <><ul className="outcome-list">{outcomes.data.items.map(item => <li key={item.experiment_id}>
                <div><strong>{runName(item.experiment_id)}</strong><p>Answer {item.answer ?? '—'} · Expected {item.expected_answer ?? '—'}</p></div>
                <Badge status={item.status} /></li>)}</ul><Pagination {...outcomes.data} change={setOutcomeOffset} /></>}
            </State>
          </Panel>
        </div>
      </div>}
    </State>
  </>
}

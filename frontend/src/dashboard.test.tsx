import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { Laboratory } from './Laboratory'
import { endpoint } from './api'
import { Overview } from './Overview'

vi.mock('./charts', () => ({ Chart: ({ label }: { label: string }) => <div aria-label={label} /> }))

const json = (value: unknown) => new Response(JSON.stringify(value), {
  headers: { 'content-type': 'application/json' },
})
const page = <T,>(items: T[], total = items.length, offset = 0) => ({ items, total, offset, limit: 12 })

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

describe('local dashboard', () => {
  it('encodes same-origin API filters and preserves zero severity', () => {
    expect(endpoint('/dataset', { severity: 0, category: '', original_id: 'x/y' }))
      .toBe('/api/dataset?severity=0&original_id=x%2Fy')
  })

  it('renders backend counts and safely handles a connection failure', async () => {
    const fetch = vi.fn((url: string) => url === '/api/dataset/coverage'
      ? Promise.reject(new TypeError('unavailable')) : Promise.resolve(json(url.includes('/experiments') ? page([]) : [])))
    vi.stubGlobal('fetch', fetch)
    render(<Overview />)
    const error = await screen.findByRole('alert')
    expect(error.textContent).toContain('Cannot connect to the local backend')
    fetch.mockImplementation((url: string) => Promise.resolve(json(url === '/api/dataset/coverage'
      ? { total: 4200, development: 1050, research_test_locked: 3150 }
      : url.includes('/experiments') ? page([]) : [])))
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText('4,200')).toBeTruthy()
  })

  it('requests the matched original, features and outcomes, and resets the gallery on filtering', async () => {
    const variant = { id: 'variant', original_id: 'dev_001', category: 'object_counting', transformation: 'blur', severity: 4, question: 'How many circles?' }
    const fetch = vi.fn((url: string) => {
      if (url.includes('/features')) return Promise.resolve(json({ laplacian_variance: 1.5 }))
      if (url.includes('/outcomes')) return Promise.resolve(json(page([])))
      if (url.includes('original_id')) return Promise.resolve(json(page([{ ...variant, id: 'original', transformation: 'clean', severity: 0 }])))
      if (url.includes('category=text_recognition')) return Promise.resolve(json(page([])))
      return Promise.resolve(json(page([variant], 20, url.includes('offset=12') ? 12 : 0)))
    })
    vi.stubGlobal('fetch', fetch)
    render(<Laboratory />)
    const original = await screen.findByAltText('Matched original source image')
    expect(original.getAttribute('src')).toBe('/api/dataset/original/image')
    expect(await screen.findByText('Laplacian variance')).toBeTruthy()
    expect(await screen.findByText('No real-model outcomes recorded for this image.')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Next' }))
    await waitFor(() => expect(fetch.mock.calls.some(([url]) => url.includes('offset=12'))).toBe(true))
    fireEvent.change(screen.getByLabelText('Task category'), { target: { value: 'text_recognition' } })
    expect(await screen.findByText('No development images match these filters.')).toBeTruthy()
    expect(fetch.mock.calls.some(([url]) => url.includes('category=text_recognition') && url.includes('offset=0'))).toBe(true)
  })
})

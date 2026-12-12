import { Component, lazy, StrictMode, Suspense, useEffect, useState, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { Activity, BarChart3, Database, FlaskConical, LayoutDashboard, ScanLine, ShieldCheck, Workflow } from 'lucide-react'
import { Overview } from './Overview'
import './styles.css'

const Analytics = lazy(() => import('./Analytics').then(module => ({ default: module.Analytics })))
const Experiments = lazy(() => import('./Experiments').then(module => ({ default: module.Experiments })))
const Insights = lazy(() => import('./Insights').then(module => ({ default: module.Insights })))
const Laboratory = lazy(() => import('./Laboratory').then(module => ({ default: module.Laboratory })))

class PageBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }

  render() {
    return this.state.failed
      ? <div className="message error" role="alert">This page could not load.
        <button onClick={() => window.location.reload()}>Reload dashboard</button>
      </div>
      : this.props.children
  }
}

const pages = {
  overview: { label: 'Overview', icon: LayoutDashboard, view: Overview },
  laboratory: { label: 'Image Laboratory', icon: ScanLine, view: Laboratory },
  experiments: { label: 'Experiment Explorer', icon: FlaskConical, view: Experiments },
  analytics: { label: 'Research Analytics', icon: BarChart3, view: Analytics },
  insights: { label: 'Machine Learning Insights', icon: Workflow, view: Insights },
}
type PageName = keyof typeof pages
function currentPage(): PageName {
  const value = window.location.hash.slice(1)
  return Object.hasOwn(pages, value) ? value as PageName : 'overview'
}

function App() {
  const [route, navigate] = useState(currentPage)
  useEffect(() => {
    function onRoute() {
      navigate(currentPage())
      window.scrollTo(0, 0)
      document.getElementById('content')?.focus({ preventScroll: true })
    }
    window.addEventListener('hashchange', onRoute)
    return () => window.removeEventListener('hashchange', onRoute)
  }, [])
  const Page = pages[route].view
  useEffect(() => { document.title = `${pages[route].label} | ModelStress` }, [route])
  return <div className="app-shell">
    <a className="skip" href="#content" onClick={event => { event.preventDefault(); document.getElementById('content')?.focus() }}>Skip to content</a>
    <aside className="sidebar">
      <a className="brand" href="#overview"><span><Activity size={23} /></span><div><strong>ModelStress</strong><small>Research workspace</small></div></a>
      <nav aria-label="Main navigation">
        {Object.entries(pages).map(([key, { label, icon: Icon }]) =>
          <a key={key} href={`#${key}`} aria-current={route === key ? 'page' : undefined} title={label}><Icon size={18} /><span>{label}</span></a>)}
      </nav>
      <div className="sidebar-foot"><ShieldCheck size={17} /><span>Research holdout protected</span></div>
    </aside>
    <div className="workspace">
      <div className="topbar"><span><Database size={16} /> Local research index</span><span className="local">Read-only</span></div>
      <main id="content" tabIndex={-1}><PageBoundary key={route}>
        <Suspense fallback={<p className="message" role="status">Loading page…</p>}><Page /></Suspense>
      </PageBoundary></main>
    </div>
  </div>
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)

import { useCallback, useEffect, useState, type FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Link, NavLink, Navigate, Route, Routes } from 'react-router-dom'
import {
  ArrowRight, AudioLines, CalendarDays, ChartNoAxesCombined, ClipboardList, Cpu, Database,
  DoorOpen, Gauge, LogOut, Menu, ScanFace, Settings2, ShieldCheck, UserRoundPlus, UsersRound,
} from 'lucide-react'
import { api, send, tokenKey, useResource, type Job, type SystemInfo } from './api'
import { Models, Settings, SystemPage } from './admin'
import { Dashboard, Logs, People, Reports } from './attendance'
import { CameraPicker } from './camera'
import { Datasets } from './datasets'
import { Enrollment } from './enrollment'
import { Kiosk } from './kiosk'
import { Training } from './training'
import { Brand, Card, Notice, Page, State, Theme, Toast } from './ui'
import './styles.css'

type Admin = { username: string; role: string }

function Auth({ onAuth, expired }: { onAuth: (token: string, first: boolean) => void; expired: boolean }) {
  const { data, loading, error, reload } = useResource<{ required: boolean }>('/auth/setup')
  const [busy, setBusy] = useState(false)
  const [failure, setFailure] = useState('')
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const values = new FormData(event.currentTarget)
    setBusy(true); setFailure('')
    try {
      const response = await send<{ access_token: string }>(data?.required ? '/auth/setup' : '/auth/admin/login', {
        username: values.get('username'), password: values.get('password'),
      })
      onAuth(response.access_token, Boolean(data?.required))
    } catch (err) { setFailure((err as Error).message) }
    finally { setBusy(false) }
  }
  return <div className="auth-layout">
    <header className="auth-header"><Brand /><div className="actions"><Link className="quiet-link" to="/kiosk">Open kiosk <ArrowRight size={15} /></Link><Theme /></div></header>
    <main className="auth-content">
      <div className="auth-card">
        <div className="auth-icon"><ShieldCheck size={28} /></div>
        <State loading={loading} error={error}>
          <h1>{data?.required ? 'Create your admin account' : 'Sign in to VisiTrack'}</h1>
          <p>{data?.required ? 'Set up attendance on this laptop.' : 'Manage attendance, enrollment and models.'}</p>
          {expired && <Notice>Your session expired. Sign in to continue.</Notice>}
          {failure && <Notice error>{failure}</Notice>}
          <form className="stack" onSubmit={submit}>
            <label className="field">Username<input name="username" autoComplete="username" autoFocus required maxLength={80} /></label>
            <label className="field">Password<input name="password" type="password" required
              autoComplete={data?.required ? 'new-password' : 'current-password'} minLength={data?.required ? 12 : undefined} />
              {data?.required && <small>Use at least 12 characters.</small>}</label>
            <button className="button" disabled={busy} type="submit">
              {data?.required ? 'Create admin account' : 'Sign in'} <ArrowRight size={17} />
            </button>
          </form>
        </State>
        {error && <button className="button secondary" onClick={reload}>Retry connection</button>}
      </div>
      <div className="auth-art" aria-hidden="true"><div className="scan-window"><ScanFace size={140} strokeWidth={0.8} /></div></div>
    </main>
  </div>
}

function Welcome({ notify, complete }: { notify: (value: string) => void; complete: () => void }) {
  const system = useResource<SystemInfo>('/admin/system')
  const [job, setJob] = useState<Job>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const ready = system.data?.ml_available && system.data?.weights_ready
  async function prepare() {
    setBusy(true); setError('')
    try { setJob(await send<Job>('/jobs/weights')); notify('Model preparation queued.') }
    catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }
  return <Page title="Set up VisiTrack" description="Prepare the camera and model, then enroll the first person."
    actions={<Link className="button secondary" to="/" onClick={complete}>Go to dashboard</Link>}>
    {error && <Notice error>{error}</Notice>}
    <div className="onboarding">
      <Card title={<><VideoIcon /> Choose a camera</>}><CameraPicker /></Card>
      <Card title={<><Cpu size={19} /> Prepare the model</>}>
        <State loading={system.loading} error={system.error}>{system.data && <>
          {ready ? <p>The model is ready{system.data.mock ? ' in mock mode' : ''}.</p>
            : system.data.ml_available ? <p>Download the pretrained baseline once. The app uses the local file after setup.</p>
              : <Notice>Install <code>requirements-ml.txt</code> and restart VisiTrack.</Notice>}
          <div className="actions">
            {system.data.ml_available && !ready && !job && <button className="button" disabled={busy} onClick={prepare}>Download baseline</button>}
            {job && <Link className="button secondary" to={`/training?job=${job.id}`}>Watch download</Link>}
            {!ready && <button className="button secondary" onClick={system.reload}>Check readiness</button>}
          </div>
        </>}</State>
      </Card>
      <Card title={<><UserRoundPlus size={19} /> Enroll the first person</>}>
        <p>Get consent and capture seven photos. Use enrollment to review each accepted crop.</p>
        <Link className="button" to="/enrollment" onClick={complete}>Enroll person <ArrowRight size={16} /></Link>
      </Card>
    </div>
  </Page>
}

function VideoIcon() { return <ScanFace size={19} /> }

const navigation = [
  ['/', 'Overview', Gauge], ['/people', 'People', UsersRound], ['/reports', 'Reports', CalendarDays],
  ['/logs', 'Activity logs', ClipboardList], ['/datasets', 'Datasets', Database],
  ['/training', 'Training', ChartNoAxesCombined], ['/models', 'Models', AudioLines],
  ['/settings', 'Settings', Settings2], ['/system', 'System', Cpu],
] as const

function Shell({ user, logout, first, complete }: {
  user: Admin; logout: () => void; first: boolean; complete: () => void
}) {
  const [collapsed, setCollapsed] = useState(localStorage.getItem('visitrack-sidebar') === 'collapsed')
  const [message, setMessage] = useState('')
  const dismiss = useCallback(() => setMessage(''), [])
  return <div className={`app-shell ${collapsed ? 'collapsed' : ''}`}>
    <a className="skip-link" href="#main">Skip to content</a>
    <aside className="sidebar">
      <Link to="/" className="brand-link" aria-label="VisiTrack overview"><Brand /></Link>
      <nav aria-label="Main navigation">{navigation.map(([path, name, Icon], index) =>
        <NavLink end={path === '/'} key={path} to={path} title={name} aria-label={name}
          className={({ isActive }) => `nav-link ${isActive ? 'active' : ''} ${[4, 7].includes(index) ? 'nav-group' : ''}`}>
          <Icon size={19} /><span>{name}</span>
        </NavLink>)}</nav>
      <div className="sidebar-footer"><span className="status-dot" /> <span>Local workspace</span></div>
    </aside>
    <div className="workspace">
      <header className="topbar">
        <button className="icon-button" aria-label={collapsed ? 'Expand navigation' : 'Collapse navigation'} onClick={() => {
          localStorage.setItem('visitrack-sidebar', collapsed ? 'expanded' : 'collapsed')
          setCollapsed(!collapsed)
        }}><Menu size={19} /></button>
        <div className="top-actions">
          {user.role === 'ADMIN' && <Link className="button secondary" to="/enrollment" onClick={complete}><UserRoundPlus size={17} /> Enroll person</Link>}
          <Link className="button secondary" to="/kiosk"><DoorOpen size={17} /> Open kiosk</Link>
          <Theme />
          <button className="icon-button" aria-label="Sign out" title={`Sign out ${user.username}`} onClick={logout}><LogOut size={19} /></button>
        </div>
      </header>
      <main id="main" className="main" tabIndex={-1}>
        <Routes>
          <Route path="/" element={first ? <Navigate replace to="/welcome" /> : <Dashboard />} />
          <Route path="/welcome" element={<Welcome notify={setMessage} complete={complete} />} />
          <Route path="/enrollment" element={<Enrollment notify={setMessage} />} />
          <Route path="/people" element={<People notify={setMessage} />} />
          <Route path="/reports" element={<Reports notify={setMessage} />} />
          <Route path="/logs" element={<Logs />} />
          <Route path="/datasets" element={<Datasets notify={setMessage} />} />
          <Route path="/training" element={<Training notify={setMessage} />} />
          <Route path="/models" element={<Models notify={setMessage} />} />
          <Route path="/settings" element={<Settings notify={setMessage} />} />
          <Route path="/system" element={<SystemPage notify={setMessage} />} />
          <Route path="*" element={<Navigate replace to="/" />} />
        </Routes>
      </main>
    </div>
    {message && <Toast message={message} onClose={dismiss} />}
  </div>
}

function AdminApp() {
  const [token, setToken] = useState(sessionStorage.getItem(tokenKey))
  const [user, setUser] = useState<Admin>()
  const [error, setError] = useState('')
  const [expired, setExpired] = useState(false)
  const [first, setFirst] = useState(sessionStorage.getItem('visitrack-first') === 'true')

  useEffect(() => {
    const expire = () => { setToken(null); setUser(undefined); setExpired(true) }
    window.addEventListener('visitrack-expired', expire)
    return () => window.removeEventListener('visitrack-expired', expire)
  }, [])
  useEffect(() => {
    if (!token) return
    const controller = new AbortController()
    setError('')
    api<Admin>('/auth/admin/me', { signal: controller.signal }).then((value) => {
      if (!controller.signal.aborted) setUser(value)
    }).catch((err: Error) => { if (!controller.signal.aborted) setError(err.message) })
    const remaining = (() => {
      try {
        const encoded = token.split('.')[1].replaceAll('-', '+').replaceAll('_', '/')
        return JSON.parse(atob(encoded)).exp * 1000 - Date.now()
      } catch { return 0 }
    })()
    const expiry = setTimeout(() => {
      sessionStorage.removeItem(tokenKey)
      window.dispatchEvent(new Event('visitrack-expired'))
    }, Math.max(0, remaining))
    return () => { controller.abort(); clearTimeout(expiry) }
  }, [token])

  if (!token) return <Auth expired={expired} onAuth={(value, isFirst) => {
    sessionStorage.setItem(tokenKey, value)
    if (isFirst) { sessionStorage.setItem('visitrack-first', 'true'); setFirst(true) }
    setToken(value); setExpired(false)
  }} />
  if (!user) return <div className="auth-layout"><header className="auth-header"><Brand /><Theme /></header>
    <main className="auth-wait"><State error={error} loading={!error} />
      {error && <button className="button secondary" onClick={() => { sessionStorage.removeItem(tokenKey); setToken(null) }}>Return to sign in</button>}
    </main></div>
  return <Shell user={user} first={first} complete={() => { sessionStorage.removeItem('visitrack-first'); setFirst(false) }}
    logout={() => { sessionStorage.removeItem(tokenKey); setToken(null); setUser(undefined) }} />
}

createRoot(document.getElementById('root')!).render(<BrowserRouter><Routes>
  <Route path="/kiosk" element={<Kiosk />} /><Route path="/*" element={<AdminApp />} />
</Routes></BrowserRouter>)

import { useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { CalendarClock, CalendarDays, Download, Search, UserCheck, UserMinus, UsersRound } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { request, send, useResource, type EventRow, type Person } from './api'
import { Badge, Card, Dialog, humanize, localTime, Notice, Page, State, Table } from './ui'

const actionLabel = (value: string) => value === 'LOGIN' ? 'Check-in' : value === 'LOGOUT' ? 'Check-out' : 'Auto check-out'

const personLabel = (person: Pick<Person, 'display_name' | 'employee_id'>) =>
  person.employee_id ? `${person.display_name} (${person.employee_id})` : person.display_name

function EventTable({ rows }: { rows: EventRow[] }) {
  return <Table head={['Person', 'Employee ID', 'Event', 'Local time']}>{rows.map((row) =>
    <tr key={row.id}><td className="strong">{row.person}</td><td>{row.employee_id || '—'}</td>
      <td><Badge tone={row.action === 'LOGIN' ? 'good' : ''}>{actionLabel(row.action)}</Badge></td>
      <td>{localTime(row.timestamp)}</td></tr>)}</Table>
}

type DashboardData = {
  date: string; timezone: string; present: number; absent: number; late: number;
  checked_in: { name: string; time: string }[]; attempts: Record<string, number>; timeline: EventRow[]
}

export function Dashboard() {
  const { data, error, loading } = useResource<DashboardData>('/admin/dashboard')
  const metrics = [
    ['Present today', data?.present, UserCheck], ['Absent today', data?.absent, UserMinus],
    ['Late arrivals', data?.late, CalendarClock], ['Currently in', data?.checked_in.length, UsersRound],
  ] as const
  const activity = Object.entries(data?.attempts || {}).map(([status, count]) => ({ status: humanize(status), count }))
  return <Page title="Attendance overview" description="See who’s in and review today’s activity."
    actions={data && <span className="date-chip"><CalendarDays size={16} /> {data.date} · {data.timezone}</span>}>
    <State error={error} loading={loading && !data}>
      {data && <>
        <div className="metrics">{metrics.map(([label, value, Icon]) => <Card key={label}>
          <div className="metric-header"><span>{label}</span><span className="metric-icon"><Icon size={18} /></span></div>
          <div className="metric-value">{value}</div>
        </Card>)}</div>
        <div className="two-columns">
          <Card title="Attendance timeline" actions={<Link className="quiet-link" to="/reports">View reports</Link>}>
            <State empty={data.timeline.length ? undefined : 'Attendance will appear here after the first check-in.'}>
              <EventTable rows={data.timeline} />
            </State>
          </Card>
          <div className="stack">
            <Card title="Recognition attempts">
              {activity.length === 0 ? <State empty="No recognition attempts today." /> : <div className="chart">
                <ResponsiveContainer width="100%" height={200}><BarChart data={activity} margin={{ left: -26, right: 7, bottom: 5 }}>
                  <CartesianGrid vertical={false} stroke="var(--border)" />
                  <XAxis dataKey="status" stroke="var(--muted)" fontSize={11} /><YAxis stroke="var(--muted)" allowDecimals={false} />
                  <Tooltip contentStyle={{ background: 'var(--surface)', borderColor: 'var(--border)', color: 'var(--ink)' }} />
                  <Bar dataKey="count" fill="var(--accent)" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                </BarChart></ResponsiveContainer>
              </div>}
            </Card>
            <Card title="Currently checked in">
              <State empty={data.checked_in.length ? undefined : 'There are no open check-ins.'}>
                <ul className="list">{data.checked_in.map((row) => <li key={`${row.name} ${row.time}`}><strong>{row.name}</strong><span>{localTime(row.time, false)}</span></li>)}</ul>
              </State>
            </Card>
          </div>
        </div>
      </>}
    </State>
  </Page>
}

export function People({ notify }: { notify: (message: string) => void }) {
  const people = useResource<Person[]>('/users')
  const [search, setSearch] = useState('')
  const [selected, setSelected] = useState<Person>()
  const [confirm, setConfirm] = useState<'delete' | 'status'>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [employeeId, setEmployeeId] = useState('')
  const entries = (people.data || []).filter((person) => `${person.display_name} ${person.employee_id || ''}`.toLowerCase().includes(search.toLowerCase()))

  async function modify() {
    if (!selected) return
    setBusy(true); setError('')
    try {
      if (confirm === 'delete') {
        await send(`/users/${selected.id}`, undefined, 'DELETE')
        setSelected(undefined)
        notify('Person and linked data deleted.')
      } else {
        const updated = await send<Person>(`/users/${selected.id}?is_active=${!selected.is_active}`, undefined, 'PATCH')
        setSelected(updated)
        notify(updated.is_active ? 'Person activated.' : 'Person deactivated.')
      }
      setConfirm(undefined)
      people.reload()
    } catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }

  async function saveEmployeeId() {
    if (!selected) return
    setBusy(true); setError('')
    try {
      const query = new URLSearchParams({ employee_id: employeeId })
      setSelected(await send<Person>(`/users/${selected.id}?${query}`, undefined, 'PATCH'))
      notify('Employee ID saved.')
      people.reload()
    } catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }

  return <Page title="People" description="Manage enrollment, consent and attendance access."
    actions={<Link className="button" to="/enrollment">Enroll person</Link>}>
    <Card title="Directory" actions={<label className="search"><Search size={16} /><input aria-label="Search people"
      placeholder="Search names or IDs…" value={search} onChange={(event) => setSearch(event.target.value)} /></label>}>
      <State loading={people.loading && !people.data} error={people.error}
        empty={!entries.length ? (search ? 'No people match your search.' : 'No people enrolled yet.') : undefined}>
        <Table head={['Person', 'Employee ID', 'Status', 'Consent', '']}>{entries.map((person) => <tr key={person.id}>
          <td className="strong">{person.display_name}</td><td>{person.employee_id || '—'}</td>
          <td><Badge tone={person.needs_reenrollment ? 'warn' : person.is_active ? 'good' : ''}>
            {person.needs_reenrollment ? 'Needs re-enrollment' : person.is_active ? 'Active' : 'Inactive'}
          </Badge></td>
          <td>{person.consent_at ? 'Recorded' : 'Required'}</td>
          <td><button className="button small secondary" onClick={() => { setSelected(person); setEmployeeId(person.employee_id || ''); setError('') }}>View</button></td>
        </tr>)}</Table>
      </State>
    </Card>
    {selected && <Dialog title={selected.display_name} onClose={() => { setSelected(undefined); setConfirm(undefined) }}>
      {error && <Notice error>{error}</Notice>}
      {confirm ? <>
        <p>{confirm === 'delete'
          ? 'Delete this person, attendance, embeddings, stored crops and linked dataset samples? This action is permanent.'
          : `${selected.is_active ? 'Deactivate' : 'Reactivate'} attendance recognition for this person?`}</p>
        <div className="actions"><button className={`button ${confirm === 'delete' ? 'danger' : ''}`} onClick={modify} disabled={busy}>
          {confirm === 'delete' ? 'Delete person and data' : selected.is_active ? 'Deactivate person' : 'Reactivate person'}
        </button><button className="button secondary" onClick={() => setConfirm(undefined)} disabled={busy}>Cancel</button></div>
      </> : <>
        <p className="muted">{selected.consent_at ? `Consent recorded ${localTime(selected.consent_at)}.` : 'Consent has not been recorded.'}</p>
        <form className="actions" onSubmit={(event) => { event.preventDefault(); void saveEmployeeId() }}>
          <label className="field">Employee ID<input value={employeeId} maxLength={40} onChange={(event) => setEmployeeId(event.target.value)} /></label>
          <button className="button secondary" type="submit" disabled={busy || employeeId.trim() === (selected.employee_id || '')}>Save ID</button>
        </form>
        <div className="actions"><Link className="button" to={`/enrollment?person=${selected.id}`}>Re-enroll</Link>
          <Link className="button secondary" to={`/reports?person=${selected.id}`}>Attendance history</Link>
          <button className="button secondary" onClick={() => setConfirm('status')}>{selected.is_active ? 'Deactivate' : 'Reactivate'}</button>
          <button className="button danger" onClick={() => setConfirm('delete')}>Delete data</button>
        </div>
      </>}
    </Dialog>}
  </Page>
}

type ReportFilter = { start: string; end: string; person: string }
function queryString(filter: ReportFilter) {
  const query = new URLSearchParams()
  if (filter.start) query.set('start', filter.start)
  if (filter.end) query.set('end', filter.end)
  if (filter.person) query.set('user_id', filter.person)
  return query.toString()
}

export function Reports({ notify }: { notify: (message: string) => void }) {
  const [query] = useSearchParams()
  const [filter, setFilter] = useState<ReportFilter>({ start: '', end: '', person: query.get('person') || '' })
  const [used, setUsed] = useState(filter)
  const [view, setView] = useState('events')
  const [exportError, setExportError] = useState('')
  const people = useResource<Person[]>('/users')
  const dashboard = useResource<DashboardData>('/admin/dashboard')
  const rows = useResource<EventRow[]>(`/admin/reports?${queryString(used)}`)
  async function exportReport(format: 'csv' | 'xlsx') {
    setExportError('')
    try {
      const response = await request(`/admin/reports?${queryString(used)}&format=${format}`)
      const href = URL.createObjectURL(await response.blob())
      const link = document.createElement('a')
      link.href = href; link.download = `attendance.${format}`; link.click()
      setTimeout(() => URL.revokeObjectURL(href), 1000)
      notify(`Attendance exported to ${format.toUpperCase()}.`)
    } catch (err) { setExportError((err as Error).message) }
  }

  const groups = new Map<string, EventRow[]>()
  for (const row of rows.data || []) {
    const key = view === 'person' ? personLabel({ display_name: row.person, employee_id: row.employee_id }) : row.timestamp.slice(0, 10)
    groups.set(key, [...(groups.get(key) || []), row])
  }
  return <Page title="Attendance reports" description={`Filter and export events${dashboard.data ? ` in ${dashboard.data.timezone}` : ''}.`}
    actions={<><button className="button secondary" onClick={() => void exportReport('csv')}><Download size={16} /> Export CSV</button>
      <button className="button secondary" onClick={() => void exportReport('xlsx')}><Download size={16} /> Export XLSX</button></>}>
    {exportError && <Notice error>{exportError}</Notice>}
    <Card title="Filters">
      <form className="filters" onSubmit={(event) => { event.preventDefault(); setUsed({ ...filter }) }}>
        <label className="field">From<input type="date" value={filter.start} onChange={(event) => setFilter({ ...filter, start: event.target.value })} /></label>
        <label className="field">Through<input type="date" value={filter.end} onChange={(event) => setFilter({ ...filter, end: event.target.value })} /></label>
        <label className="field">Person<select value={filter.person} onChange={(event) => setFilter({ ...filter, person: event.target.value })}>
          <option value="">All people</option>{(people.data || []).map((person) =>
            <option key={person.id} value={person.id}>{personLabel(person)}</option>)}
        </select></label>
        <button className="button" type="submit">Apply filters</button>
      </form>
    </Card>
    <Card title="Results" actions={<select aria-label="Report view" value={view} onChange={(event) => setView(event.target.value)}>
      <option value="events">All events</option><option value="person">By person</option><option value="day">By day</option>
    </select>}>
      <State loading={rows.loading} error={rows.error} empty={rows.data?.length === 0 ? 'No attendance events match these filters.' : undefined}>
        {view === 'events' ? <EventTable rows={rows.data || []} /> : [...groups.entries()].map(([title, events]) =>
          <details className="report-group" key={title} open><summary>{title} <Badge>{events.length}</Badge></summary>
            <EventTable rows={events} /></details>)}
      </State>
    </Card>
  </Page>
}

type LogRow = { timestamp: string; action?: string; status?: string; actor?: string; target?: string; model?: string; detail?: object }
export function Logs() {
  const [kind, setKind] = useState('authentication')
  const [filter, setFilter] = useState('')
  const resource = useResource<LogRow[]>(`/admin/logs/${kind}?${new URLSearchParams({ filter }).toString()}`)
  return <Page title="Activity logs" description="Review recognition outcomes and administrative changes.">
    <Card title="Event logs" actions={<div className="actions">
      <select aria-label="Log type" value={kind} onChange={(event) => { setKind(event.target.value); setFilter('') }}>
        <option value="authentication">Authentication</option><option value="audit">Audit</option>
      </select>
      {kind === 'authentication' ? <select aria-label="Status filter" value={filter} onChange={(event) => setFilter(event.target.value)}>
        <option value="">All statuses</option>{['success', 'unknown', 'low_quality', 'spoof_rejected', 'no_face', 'cooldown'].map((status) =>
          <option key={status} value={status}>{humanize(status)}</option>)}
      </select> : <input aria-label="Filter by action" placeholder="Exact action…" value={filter} onChange={(event) => setFilter(event.target.value)} />}
    </div>}>
      <State loading={resource.loading} error={resource.error} empty={resource.data?.length === 0 ? 'No matching log entries.' : undefined}>
        <Table head={['Local time', 'Event', kind === 'audit' ? 'Actor' : 'Model', 'Detail']}>
          {(resource.data || []).map((row, i) => <tr key={i}>
            <td>{localTime(row.timestamp)}</td><td><Badge tone={row.status === 'success' ? 'good' : ''}>{humanize(row.action || row.status || '')}</Badge></td>
            <td>{row.actor || row.model || '—'}</td><td className="wrap-text">{row.detail ? JSON.stringify(row.detail) : row.target || '—'}</td>
          </tr>)}
        </Table>
      </State>
    </Card>
  </Page>
}

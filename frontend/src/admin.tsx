import { useState, type FormEvent } from 'react'
import { Link } from 'react-router-dom'
import { ArrowDownToLine, Cpu, HardDrive, Shield, Video } from 'lucide-react'
import { send, useResource, type Dataset, type Evaluation, type Job, type Score, type SystemInfo } from './api'
import { CameraPicker } from './camera'
import { Badge, Card, Dialog, gib, localTime, Notice, Page, percent, State, Table } from './ui'
import { ScoreTable, VerificationChart } from './training'

type SettingsData = {
  timezone: string; work_start: string; work_end: string; grace_minutes: number;
  threshold: number | null; liveness: boolean; vote_frames: number; frame_rate: number;
  cooldown_seconds: number; min_blur: number; min_brightness: number; max_brightness: number;
  min_face_ratio: number; max_yaw: number; score_strategy: string; score_top_k: number;
  retention_days: number; encryption_enabled: boolean
}

function SettingsForm({ data, notify }: { data: SettingsData; notify: (message: string) => void }) {
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const numberFields = [
    ['Grace period (minutes)', 'grace_minutes', 0, 180, 1],
    ['Consecutive matching frames', 'vote_frames', 1, 30, 1],
    ['Frames per second', 'frame_rate', 1, 15, 1],
    ['Duplicate event cooldown (seconds)', 'cooldown_seconds', 0, 3600, 1],
    ['Minimum blur score', 'min_blur', 0, undefined, 0.1],
    ['Minimum brightness', 'min_brightness', 0, 255, 1],
    ['Maximum brightness', 'max_brightness', 0, 255, 1],
    ['Minimum face area ratio', 'min_face_ratio', 0, 1, 0.01],
    ['Maximum absolute yaw (degrees)', 'max_yaw', 0, 90, 1],
    ['Prototype count for top-k scoring', 'score_top_k', 1, 20, 1],
    ['Crop and recognition-log retention (days)', 'retention_days', 0, 3650, 1],
  ] as const
  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const config: Record<string, unknown> = Object.fromEntries(form)
    for (const [, key] of numberFields) config[key] = Number(form.get(key))
    config.threshold = form.get('threshold') === '' ? null : Number(form.get('threshold'))
    config.liveness = form.has('liveness')
    setError(''); setBusy(true)
    try { await send('/settings', config, 'PUT'); notify('Settings saved.') }
    catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }
  function input(key: typeof numberFields[number][1]) {
    const [title, , min, max, step] = numberFields.find((row) => row[1] === key)!
    return <label className="field" key={key}>{title}<input name={key} type="number" required defaultValue={data[key]} min={min} max={max} step={step} /></label>
  }
  return <form className="stack" onSubmit={save}>
    {error && <Notice error>{error}</Notice>}
    <Card title="Work schedule">
      <div className="form-grid">
        <label className="field">Time zone<input name="timezone" required defaultValue={data.timezone} placeholder="Asia/Kolkata" />
          <small>Use an IANA time zone, such as Asia/Kolkata or America/New_York.</small></label>
        <label className="field">Work starts<input name="work_start" type="time" required defaultValue={data.work_start.slice(0, 5)} /></label>
        <label className="field">Work ends<input name="work_end" type="time" required defaultValue={data.work_end.slice(0, 5)} /></label>
        {input('grace_minutes')}
      </div>
    </Card>
    <Card title="Recognition">
      <div className="form-grid">
        <label className="field">Match threshold override<input name="threshold" type="number" min={-1} max={1} step="any" defaultValue={data.threshold ?? ''} />
          <small>Leave blank to use the active model’s calibrated threshold or the configured default.</small></label>
        <label className="field">Scoring strategy<select name="score_strategy" defaultValue={data.score_strategy}>
          <option value="max">Best enrollment sample</option><option value="top_k">Average of best samples</option>
          <option value="mean">Mean embedding</option>
        </select></label>
        {input('score_top_k')}{input('vote_frames')}{input('frame_rate')}{input('cooldown_seconds')}
        <label className="check"><input name="liveness" type="checkbox" defaultChecked={data.liveness} />
          <span>Require a randomized head movement for kiosk scans and enrollment.</span></label>
      </div>
      <details className="report-group"><summary>Quality thresholds</summary>
        <p className="muted">Yaw uses a coarse estimate from five face landmarks. Adjust the quality gates for your camera and lighting.</p>
        <div className="form-grid">{(['min_blur', 'min_brightness', 'max_brightness', 'min_face_ratio', 'max_yaw'] as const).map(input)}</div>
      </details>
    </Card>
    <Card title={<><Shield size={17} /> Privacy and retention</>}>
      <p>Encryption for new biometric data <Badge tone={data.encryption_enabled ? 'good' : ''}>{data.encryption_enabled ? 'Enabled' : 'Disabled'}</Badge></p>
      <div className="form-grid">{input('retention_days')}</div>
      <p className="muted">Set zero to keep crops and recognition logs until deletion. View or delete a person’s data in People.</p>
    </Card>
    <div><button className="button" disabled={busy}>Save settings</button></div>
  </form>
}

export function Settings({ notify }: { notify: (message: string) => void }) {
  const resource = useResource<SettingsData>('/settings')
  return <Page title="Settings" description="Set local work hours, camera preferences and recognition controls.">
    <State loading={resource.loading} error={resource.error}>{resource.data &&
      <SettingsForm data={resource.data} notify={notify} />}</State>
    <Card title={<><Video size={17} /> Camera preference</>}><CameraPicker /></Card>
  </Page>
}

type Model = {
  name: string; created_at: string; threshold: number | null; dataset_hash: string | null; git_commit: string | null;
  metrics?: { test?: Score; baseline?: Score; last_evaluation?: Evaluation; calibration?: Evaluation; beats_baseline?: boolean; synthetic?: boolean }
}
type Registry = { active: string; baseline: string; previous: string | null; models: Model[] }

export function Models({ notify }: { notify: (message: string) => void }) {
  const models = useResource<Registry>('/models')
  const datasets = useResource<Dataset[]>('/datasets')
  const [name, setName] = useState('')
  const [action, setAction] = useState<'promote' | 'evaluate' | 'rollback'>()
  const [target, setTarget] = useState('eer')
  const [job, setJob] = useState<Job>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const model = models.data?.models.find((item) => item.name === name)
  const results = model?.metrics?.calibration || model?.metrics?.last_evaluation
  const candidate = results?.candidate || model?.metrics?.test
  const baseline = results?.baseline || model?.metrics?.baseline
  const needsOverride = model?.name !== models.data?.baseline && !model?.metrics?.beats_baseline
  function choose(next: typeof action) { setAction(next); setError(''); setTarget('eer') }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    setBusy(true); setError('')
    try {
      const path = `/models/${encodeURIComponent(name)}`
      const queued = action === 'evaluate' ? await send<Job>(`${path}/evaluate`, {
        dataset: form.get('dataset') || null, target, far: Number(form.get('far') || 1) / 100, calibrate: form.has('calibrate'),
      }) : action === 'rollback' ? await send<Job>('/models/rollback/current') :
        await send<Job>(`${path}/promote?override=${form.has('override')}`)
      setJob(queued); setAction(undefined); notify('Model job queued.')
    } catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }

  return <Page title="Models" description="Compare verification results, calibrate a threshold and switch the active model."
    actions={<><button className="button secondary" onClick={models.reload}>Refresh registry</button>
      <button className="button secondary" disabled={!models.data?.previous} onClick={() => choose('rollback')}>Roll back</button></>}>
    {job && <Notice>Model job queued. <Link to={`/training?job=${job.id}`}>Watch progress</Link> and refresh this registry when it finishes.</Notice>}
    <Card title="Model registry">
      <State loading={models.loading && !models.data} error={models.error}>
        <Table head={['Version', 'Status', 'EER', 'Threshold', 'Created', '']}>{(models.data?.models || []).map((item) =>
          <tr key={item.name}><td className="strong">{item.name}</td>
            <td>{models.data?.active === item.name && <Badge tone="good">Active</Badge>}
              {models.data?.baseline === item.name && <Badge>Baseline</Badge>}
              {item.metrics?.synthetic && <Badge tone="warn">Synthetic</Badge>}</td>
            <td>{percent(item.metrics?.test?.eer)}</td><td>{item.threshold?.toFixed(4) || 'Uncalibrated'}</td>
            <td>{localTime(item.created_at)}</td><td><button className="button small secondary" onClick={() => setName(item.name)}>Inspect</button></td>
          </tr>)}</Table>
      </State>
    </Card>
    {model && <Card title={model.name} actions={<div className="actions">
      <button className="button secondary" onClick={() => choose('evaluate')}>Evaluate or calibrate</button>
      <button className="button" disabled={model.name === models.data?.active} onClick={() => choose('promote')}>Promote model</button>
    </div>}>
      <div className="details-grid">
        <p><strong>Dataset hash</strong><br /><code title={model.dataset_hash || ''}>{model.dataset_hash?.slice(0, 16) || '—'}</code></p>
        <p><strong>Git commit</strong><br /><code title={model.git_commit || ''}>{model.git_commit?.slice(0, 12) || '—'}</code></p>
        <p><strong>Calibrated threshold</strong><br />{model.threshold?.toFixed(4) ?? 'Pending'}</p>
      </div>
      {candidate && baseline ? <>
        <h3>{results?.protocol || 'Held-out test identities'}</h3>
        <ScoreTable candidate={candidate} baseline={baseline} /><VerificationChart candidate={candidate} baseline={baseline} />
      </> : <State empty="No verification data yet. Run an evaluation to see operating error rates." />}
    </Card>}
    {action && <Dialog title={action === 'evaluate' ? 'Evaluate or calibrate model' : action === 'rollback' ? 'Roll back model' : 'Promote model'}
      onClose={() => setAction(undefined)}>
      <form className="stack" onSubmit={submit}>
        {error && <Notice error>{error}</Notice>}
        {action === 'evaluate' ? <>
          <label className="field">Evaluation dataset<select name="dataset">
            <option value="">Local enrolled gallery</option>{datasets.data?.filter((data) => data.preprocessed).map((data) =>
              <option key={data.id} value={data.id}>{data.name}</option>)}</select></label>
          <label className="check"><input type="checkbox" name="calibrate" /><span>Save the threshold on this model version.</span></label>
          <label className="field">Operating point<select value={target} onChange={(event) => setTarget(event.target.value)}>
            <option value="eer">EER · balance false accepts and rejects</option><option value="far">Target FAR · limit false accepts</option>
          </select></label>
          {target === 'far' && <label className="field">Target false acceptance (%)<input name="far" type="number" min={0} max={100} step="any" required defaultValue={1} /></label>}
        </> : <>
          <p>The new model activates after re-embedding completes. Anyone without consented crops will need to re-enroll.</p>
          {action === 'promote' && needsOverride && <label className="check"><input name="override" type="checkbox" required />
            <span>I understand this model has not passed comparison with the baseline. Record my override in the audit log.</span></label>}
        </>}
        <button className="button" disabled={busy}>{action === 'evaluate' ? 'Start evaluation' : action === 'rollback' ? 'Start rollback' : 'Start promotion'}</button>
      </form>
    </Dialog>}
  </Page>
}

export function SystemPage({ notify }: { notify: (message: string) => void }) {
  const system = useResource<SystemInfo>('/admin/system')
  const jobs = useResource<Job[]>('/jobs')
  const [showDoctor, setShowDoctor] = useState(false)
  const doctor = useResource<{ lines: string[] }>(showDoctor ? '/admin/doctor' : null)
  const [job, setJob] = useState<Job>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function prepare() {
    setBusy(true); setError('')
    try { setJob(await send<Job>('/jobs/weights')); notify('Model preparation queued.') }
    catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }
  return <Page title="System" description="Review model readiness, local resources and worker activity."
    actions={<button className="button secondary" onClick={() => { system.reload(); jobs.reload(); doctor.reload() }}>Refresh health</button>}>
    {error && <Notice error>{error}</Notice>}
    {job && <Notice><Link to={`/training?job=${job.id}`}>Watch model preparation</Link>, then refresh system health.</Notice>}
    <State loading={system.loading && !system.data} error={system.error}>{system.data && <>
      <div className="two-columns">
        <Card title={<><Cpu size={17} /> Runtime</>}>
          <dl className="facts"><dt>Python</dt><dd>{system.data.python}</dd><dt>Platform</dt><dd>{system.data.platform}</dd>
            <dt>Device</dt><dd>{system.data.device.toUpperCase()}</dd><dt>Time zone</dt><dd>{system.data.timezone}</dd>
            <dt>Available RAM</dt><dd>{gib(system.data.available_ram_bytes)}</dd>
            <dt>GPU memory</dt><dd>{gib(system.data.vram_bytes)}</dd></dl>
        </Card>
        <Card title={<><HardDrive size={17} /> Local storage</>}>
          <dl className="facts"><dt>Available disk</dt><dd>{gib(system.data.free_bytes)}</dd>
            <dt>Total disk</dt><dd>{gib(system.data.disk_total_bytes)}</dd><dt>Active model</dt><dd>{system.data.model}</dd>
            <dt>Threshold</dt><dd>{system.data.threshold.toFixed(4)}</dd></dl>
        </Card>
      </div>
      <Card title="Model readiness" actions={<Badge tone={system.data.ml_available && system.data.weights_ready ? 'good' : 'warn'}>
        {system.data.mock ? 'Mock recognition' : system.data.ml_available && system.data.weights_ready ? 'Ready' : 'Setup required'}
      </Badge>}>
        {!system.data.ml_available ? <Notice>Install <code>requirements-ml.txt</code> and restart VisiTrack.</Notice>
          : !system.data.weights_ready ? <button className="button" disabled={busy} onClick={prepare}><ArrowDownToLine size={17} /> Download baseline weights</button>
          : <p>The active recognition model is available on this laptop.</p>}
        <details className="report-group" onToggle={(event) => setShowDoctor(event.currentTarget.open)}><summary>Doctor diagnostics</summary>
          {showDoctor && <State error={doctor.error} loading={doctor.loading}><pre className="log">{doctor.data?.lines.join('\n')}</pre></State>}
        </details>
      </Card>
    </>}</State>
    <Card title="Recent jobs"><State error={jobs.error} loading={jobs.loading && !jobs.data}
      empty={jobs.data?.length === 0 ? 'The local job queue is empty.' : undefined}>
      <Table head={['Job', 'Status', 'Progress']}>{jobs.data?.slice(0, 12).map((item) => <tr key={item.id}>
        <td><Link to={`/training?job=${item.id}`}>{item.name}</Link></td><td><Badge>{item.status}</Badge></td><td>{Math.round(item.progress * 100)}%</td>
      </tr>)}</Table>
    </State></Card>
  </Page>
}

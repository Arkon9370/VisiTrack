import { useEffect, useState, type FormEvent } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Cpu, Play, RotateCcw, Square } from 'lucide-react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { request, send, useResource, type Dataset, type Job, type Score, type SystemInfo } from './api'
import { Badge, Card, Dialog, gib, humanize, localTime, Notice, Page, percent, State, Table } from './ui'

const done = new Set(['succeeded', 'failed', 'cancelled', 'interrupted'])

function useJob(id: string | null) {
  const [job, setJob] = useState<Job>()
  const [error, setError] = useState('')
  const [cycle, setCycle] = useState(0)
  useEffect(() => {
    if (!id) return
    const controller = new AbortController()
    setError('')
    async function read() {
      try {
        const snapshot = await request(`/jobs/${id}`, { signal: controller.signal })
        const initial = await snapshot.json() as Job
        if (!controller.signal.aborted) setJob(initial)
        if (done.has(initial.status)) return
        const response = await request(`/jobs/${id}/events`, { signal: controller.signal })
        if (!response.body) throw new Error('Live updates are unavailable.')
        const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
        let pending = ''
        try {
          for (;;) {
            const { value, done: ended } = await reader.read()
            if (ended) break
            pending += value
            const messages = pending.split('\n\n')
            pending = messages.pop() || ''
            for (const message of messages) {
              if (message.startsWith('data: ') && !controller.signal.aborted) {
                setJob(JSON.parse(message.slice(6)) as Job)
              }
            }
          }
        } finally { reader.releaseLock() }
      } catch (err) { if (!controller.signal.aborted) setError((err as Error).message) }
    }
    void read()
    return () => controller.abort()
  }, [id, cycle])
  return { job: job?.id === id ? job : undefined, error, reload: () => setCycle((value) => value + 1) }
}

export function ScoreTable({ candidate, baseline }: { candidate: Score; baseline: Score }) {
  return <Table head={['Metric', 'Candidate', 'Baseline']}>
    {([
      ['Equal error rate (EER)', 'eer'], ['ROC area (AUC)', 'roc_auc'],
      ['True accepts at 1% FAR', 'tar_at_far_1e2'], ['True accepts at 0.1% FAR', 'tar_at_far_1e3'],
      ['Operating false accept rate', 'operating_far'], ['Operating false reject rate', 'operating_frr'],
    ] as const).map(([title, key]) => <tr key={key}><td>{title}</td><td>{percent(candidate[key])}</td><td>{percent(baseline[key])}</td></tr>)}
    <tr><td>Genuine / impostor pairs</td><td>{candidate.n_genuine_pairs} / {candidate.n_impostor_pairs}</td>
      <td>{baseline.n_genuine_pairs} / {baseline.n_impostor_pairs}</td></tr>
  </Table>
}

export function VerificationChart({ candidate, baseline }: { candidate: Score; baseline: Score }) {
  const [kind, setKind] = useState('roc')
  const series = ([['Candidate', candidate], ['Baseline', baseline]] as const).map(([name, scores]) => ({
    name, values: scores.far.map((far, i) => ({ far, rate: kind === 'roc' ? 1 - scores.frr[i] : scores.frr[i] })).reverse(),
  }))
  return <div className="stack compact">
    <div className="actions"><select value={kind} aria-label="Verification chart" onChange={(event) => setKind(event.target.value)}>
      <option value="roc">ROC · true acceptance</option><option value="det">DET · false rejection</option>
    </select><span className="muted">Horizontal axis shows false acceptance.</span></div>
    <div className="chart">
      <ResponsiveContainer width="100%" height={255}>
        <LineChart margin={{ top: 12, left: -12, right: 20, bottom: 8 }}>
          <CartesianGrid stroke="var(--border)" />
          <XAxis dataKey="far" type="number" domain={[0, 1]} tickFormatter={(value) => `${value * 100}%`} stroke="var(--muted)" />
          <YAxis dataKey="rate" type="number" domain={[0, 1]} tickFormatter={(value) => `${value * 100}%`} stroke="var(--muted)" />
          <Tooltip formatter={(value: number) => percent(value)} labelFormatter={(value) => `FAR ${percent(Number(value))}`}
            contentStyle={{ background: 'var(--surface)', color: 'var(--ink)', borderColor: 'var(--border)' }} />
          <Legend />
          {series.map(({ name, values }, i) => <Line key={name} data={values} type="linear" dataKey="rate" name={name}
            stroke={i === 0 ? 'var(--accent)' : 'var(--chart-alt)'} dot={false} isAnimationActive={false} strokeWidth={2} />)}
        </LineChart>
      </ResponsiveContainer>
    </div>
  </div>
}

function RunCharts({ job }: { job: Job }) {
  const entries = (job.events || []).filter((entry) => entry.event === 'epoch').map((entry) => ({
    ...entry, eer: entry.validation?.eer, tar: entry.validation?.tar_at_far_1e2,
    tar001: entry.validation?.tar_at_far_1e3,
  }))
  const latest = entries.at(-1)
  if (!latest) return null
  return <>
    <div className="details-grid">
      <p><strong>Epoch</strong><br />{latest.epoch}</p><p><strong>Learning rate</strong><br />{latest.lr?.toExponential(2)}</p>
      <p><strong>Throughput</strong><br />{latest.images_per_second?.toFixed(1)} images/s</p>
      <p><strong>Estimated time remaining</strong><br />{latest.eta_seconds?.toFixed(0)} s</p>
    </div>
    <div className="two-columns">
      {[
        { name: 'Training loss and accuracy', lines: [['loss', 'Loss'], ['accuracy', 'Accuracy']] },
        { name: 'Held-out verification', lines: [['eer', 'EER'], ['baseline_eer', 'Baseline EER'], ['tar', 'TAR at FAR 1%'], ['tar001', 'TAR at FAR 0.1%']] },
      ].map((chart) => <div key={chart.name}><h3>{chart.name}</h3><div className="chart">
        <ResponsiveContainer width="100%" height={220}><LineChart data={entries} margin={{ left: -18, right: 16 }}>
          <CartesianGrid stroke="var(--border)" /><XAxis dataKey="epoch" stroke="var(--muted)" allowDecimals={false} />
          <YAxis stroke="var(--muted)" /><Tooltip contentStyle={{ background: 'var(--surface)', borderColor: 'var(--border)' }} /><Legend />
          {chart.lines.map(([key, name], i) => <Line key={key} dataKey={key} name={name} type="linear" dot={{ r: 3 }}
            stroke={['var(--accent)', 'var(--chart-alt)', 'var(--warn)', 'var(--good)'][i]} isAnimationActive={false} />)}
        </LineChart></ResponsiveContainer>
      </div></div>)}
    </div>
  </>
}

function JobDetails({ id, notify }: { id: string; notify: (message: string) => void }) {
  const { job, error, reload } = useJob(id)
  const people = useResource<{ id: string; display_name: string }[]>(job?.kind === 'promote' ? '/users' : null)
  const [confirm, setConfirm] = useState(false)
  const [actionError, setActionError] = useState('')
  const [busy, setBusy] = useState(false)
  async function act(action: 'stop' | 'resume') {
    setBusy(true); setActionError('')
    try { await send(`/jobs/${id}/${action}`); setConfirm(false); reload(); notify(action === 'stop' ? 'Stop requested.' : 'Run queued to resume.') }
    catch (err) { setActionError((err as Error).message) }
    finally { setBusy(false) }
  }
  const progress = Math.round((job?.progress || 0) * 100)
  const results = job?.result
  const score = results?.test || results?.candidate
  return <Card title={job?.name || 'Live job'} actions={<div className="actions">
    {job && <Badge tone={job.status === 'succeeded' ? 'good' : job.status === 'failed' ? 'warn' : ''}>{humanize(job.status)}</Badge>}
    {job && !done.has(job.status) && <button className="button danger small" disabled={busy || job.status === 'cancelling'} onClick={() => setConfirm(true)}><Square size={14} /> Stop job</button>}
    {job?.kind === 'train' && ['failed', 'interrupted', 'cancelled'].includes(job.status) &&
      <button className="button secondary small" disabled={busy} onClick={() => void act('resume')}><RotateCcw size={14} /> Resume run</button>}
  </div>}>
    <State loading={!job} error={error}>
      {job && <>
        {(job.error || actionError) && <Notice error>{job.error || actionError}</Notice>}
        <label className="progress-row">Progress <progress max={100} value={progress} /> <span>{progress}%</span></label>
        {job.kind === 'train' && <RunCharts job={job} />}
        {score && results?.baseline && <>
          <h3>{results.protocol || 'Held-out test identities'}</h3>
          {results.synthetic && <Notice>Metrics from generated images validate the pipeline.</Notice>}
          <ScoreTable candidate={score} baseline={results.baseline} />
          <VerificationChart candidate={score} baseline={results.baseline} />
        </>}
        {job.kind === 'promote' && job.events?.length ? <ul className="list">
          {job.events.filter((entry) => entry.event === 'reembed').map((entry, i) => <li key={i}>
            <span>{people.data?.find((person) => person.id === entry.user_id)?.display_name || entry.user_id}</span>
            <Badge tone={entry.status === 'ready' ? 'good' : 'warn'}>{humanize(entry.status || '')}</Badge>
          </li>)}
        </ul> : null}
        <details className="report-group"><summary>Worker log</summary><pre className="log">{job.logs || 'Waiting for the worker…'}</pre></details>
      </>}
    </State>
    {confirm && <Dialog title="Stop this job?" onClose={() => setConfirm(false)}><p>Training can resume from the last completed checkpoint.</p>
      {actionError && <Notice error>{actionError}</Notice>}<div className="actions">
        <button className="button danger" disabled={busy} onClick={() => void act('stop')}>Confirm stop</button>
        <button className="button secondary" onClick={() => setConfirm(false)}>Keep running</button>
      </div></Dialog>}
  </Card>
}

const presets = {
  small: { epochs: 8, batch_size: 8, head_epochs: 1, late_epochs: 2, distillation: 0.35 },
  full: { epochs: 25, batch_size: 16, head_epochs: 2, late_epochs: 3, distillation: 0.2 },
  smoke: { epochs: 1, batch_size: 8, head_epochs: 0, late_epochs: 0, distillation: 0 },
}
type Preset = keyof typeof presets

function TrainingForm({ datasets, system, onJob }: { datasets: Dataset[]; system?: SystemInfo; onJob: (job: Job) => void }) {
  const [preset, setPreset] = useState<Preset>(system?.mock ? 'smoke' : 'small')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const fields = presets[preset]
  const synthetic = preset === 'smoke' && Boolean(system?.mock)
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const numeric = ['epochs', 'batch_size', 'lr', 'margin', 'scale', 'head_epochs', 'late_epochs', 'warmup_epochs',
      'patience', 'val_fraction', 'distillation', 'seed']
    const config = Object.fromEntries(numeric.map((field) => [field, Number(form.get(field))]))
    setError(''); setBusy(true)
    try {
      onJob(await send<Job>('/jobs/train', {
        name: form.get('name') || 'Fine-tuning run', dataset: synthetic ? null : form.get('dataset'),
        config: { ...config, smoke: synthetic, loss: form.get('loss'), augmentation: form.has('augmentation'),
          mixed_precision: form.has('mixed_precision') },
      }))
    } catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }

  return <form className="stack" onSubmit={submit}>
    {error && <Notice error>{error}</Notice>}
    <label className="field">Run name<input name="name" placeholder="Fine-tuning run" maxLength={120} /></label>
    <label className="field">Preset<select value={preset} onChange={(event) => setPreset(event.target.value as Preset)}>
      <option value="small">Small-data fine-tune</option><option value="full">Full fine-tune</option>
      <option value="smoke">{system?.mock ? 'Quick smoke test' : 'Quick training check'}</option>
    </select></label>
    {!synthetic && <label className="field">Training dataset<select name="dataset" required defaultValue="">
      <option value="" disabled>Choose a preprocessed dataset</option>
      {datasets.filter((data) => data.preprocessed && data.purpose === 'training' && data.split).map((data) =>
        <option key={data.id} value={data.id}>{data.name}</option>)}
    </select></label>}
    <details className="report-group" key={preset}><summary>Advanced settings</summary>
      <p className="muted">An epoch is one pass through the training set. EER uses identities held out from training.</p>
      <div className="form-grid">
        <label className="field">Loss<select name="loss"><option value="arcface">ArcFace</option><option value="ce">Cross-entropy</option></select></label>
        <NumberField title="Epochs" name="epochs" value={fields.epochs} min={1} max={500} />
        <NumberField title="Batch size" name="batch_size" value={system?.device === 'cpu' ? 8 : fields.batch_size} min={2} max={256} />
        <NumberField title="Learning rate" name="lr" value={0.0003} min={0.000001} step={0.000001} />
        <NumberField title="ArcFace margin" name="margin" value={0.35} min={0} max={1} step={0.01} />
        <NumberField title="ArcFace scale" name="scale" value={32} min={1} max={128} />
        <NumberField title="Head-only epochs" name="head_epochs" value={fields.head_epochs} min={0} />
        <NumberField title="Late-block epochs" name="late_epochs" value={fields.late_epochs} min={0} />
        <NumberField title="Warm-up epochs" name="warmup_epochs" value={1} min={0} />
        <NumberField title="Early stopping patience" name="patience" value={4} min={1} />
        <NumberField title="Validation fraction" name="val_fraction" value={0.2} min={0.1} max={0.5} step={0.01} />
        <NumberField title="Baseline distillation" name="distillation" value={fields.distillation} min={0} max={10} step={0.01} />
        <NumberField title="Random seed" name="seed" value={42} min={0} />
        <label className="check"><input type="checkbox" name="augmentation" defaultChecked /><span>Image augmentation</span></label>
        <label className="check"><input type="checkbox" name="mixed_precision" /><span>Mixed precision on supported NVIDIA GPUs</span></label>
      </div>
    </details>
    <button type="submit" className="button" disabled={busy}><Play size={16} /> Start run</button>
  </form>
}

function NumberField({ title, name, value, min, max, step = 1 }: {
  title: string; name: string; value: number; min: number; max?: number; step?: number
}) {
  return <label className="field">{title}<input name={name} type="number" required defaultValue={value} min={min} max={max} step={step} /></label>
}

export function Training({ notify }: { notify: (message: string) => void }) {
  const [query, setQuery] = useSearchParams()
  const [creating, setCreating] = useState(false)
  const [compare, setCompare] = useState<string[]>([])
  const jobs = useResource<Job[]>('/jobs')
  const datasets = useResource<Dataset[]>('/datasets')
  const system = useResource<SystemInfo>('/admin/system')
  const selected = query.get('job')
  const comparisons = (jobs.data || []).filter((job) => compare.includes(job.id) && job.result?.test)
  return <Page title="Training and jobs" description="Fine-tune a model, track its verification scores and review local worker activity."
    actions={<><button className="button secondary" onClick={jobs.reload}>Refresh history</button>
      <button className="button" onClick={() => setCreating(true)}><Play size={16} /> New run</button></>}>
    {system.data && <Card title={<><Cpu size={17} /> Training hardware</>}>
      <div className="details-grid">
        <p><strong>Device</strong><br />{system.data.device.toUpperCase()}</p>
        <p><strong>Available RAM</strong><br />{gib(system.data.available_ram_bytes)}</p>
        <p><strong>GPU memory</strong><br />{gib(system.data.vram_bytes)}</p>
        <p><strong>Suggested batch size</strong><br />{system.data.suggested_batch_size}</p>
      </div>
      {system.data.device === 'cpu' && <p className="muted">CPU fine-tuning can be slow. Start with the suggested batch size.</p>}
    </Card>}
    {selected && <JobDetails key={selected} id={selected} notify={notify} />}
    <Card title="Job history">
      <State loading={jobs.loading && !jobs.data} error={jobs.error} empty={jobs.data?.length === 0 ? 'No jobs have been created.' : undefined}>
        <Table head={['Job', 'Status', 'Progress', 'Compare', '']}>{(jobs.data || []).map((job) =>
          <tr key={job.id}><td><strong>{job.name}</strong><small>{localTime(job.created_at)}</small></td>
            <td><Badge tone={job.status === 'succeeded' ? 'good' : ''}>{humanize(job.status)}</Badge></td>
            <td>{Math.round(job.progress * 100)}%</td><td>{job.result?.test &&
              <input type="checkbox" aria-label={`Compare ${job.name}`} checked={compare.includes(job.id)} onChange={(event) => setCompare(
                event.target.checked ? [...compare, job.id].slice(-3) : compare.filter((id) => id !== job.id),
              )} />}</td>
            <td><button className="button small secondary" onClick={() => setQuery({ job: job.id })}>Open job</button></td></tr>)}</Table>
      </State>
    </Card>
    {comparisons.length > 0 && <Card title="Run comparison"><Table head={['Run', 'EER', 'ROC AUC', 'TAR at FAR 1%', 'EER delta']}>
      {comparisons.map((job) => <tr key={job.id}><td>{job.name}</td><td>{percent(job.result?.test?.eer)}</td>
        <td>{percent(job.result?.test?.roc_auc)}</td><td>{percent(job.result?.test?.tar_at_far_1e2)}</td>
        <td>{percent(job.result?.eer_delta)}</td></tr>)}
    </Table></Card>}
    {creating && <Dialog title="New training run" onClose={() => setCreating(false)}>
      <TrainingForm datasets={datasets.data || []} system={system.data} onJob={(job) => {
        setCreating(false); setQuery({ job: job.id }); jobs.reload(); notify('Training run queued.')
      }} />
      {!system.data?.mock && <p className="muted">Prepare a dataset in <Link to="/datasets">Datasets</Link> before training.</p>}
    </Dialog>}
  </Page>
}

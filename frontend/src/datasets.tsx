import { useEffect, useState, type FormEvent } from 'react'
import { Camera, Database, FileArchive, FolderOpen, Plus, ScanFace, Trash2 } from 'lucide-react'
import { Link } from 'react-router-dom'
import { request, send, useResource, type Dataset, type Job, type Quality } from './api'
import { captureFrame, qualityHint, useCamera, VideoPreview } from './camera'
import { Badge, Card, Dialog, humanize, Notice, Page, State, Table } from './ui'

function Sample({ dataset, image }: { dataset: string; image: Dataset['samples'][number] }) {
  const [url, setUrl] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    let created = ''
    request(`/datasets/${dataset}/samples/${image.id}`, { signal: controller.signal }).then((r) => r.blob()).then((blob) => {
      if (!controller.signal.aborted) {
        created = URL.createObjectURL(blob)
        setUrl(created)
      }
    }).catch(() => {})
    return () => { controller.abort(); if (created) URL.revokeObjectURL(created) }
  }, [dataset, image.id])
  return <figure className="sample">{url ? <img src={url} alt={`Sample for ${image.identity}`} loading="lazy" /> : <ScanFace size={24} />}
    <figcaption title={image.identity}>{image.identity.length > 23 ? `${image.identity.slice(0, 8)}…` : image.identity}</figcaption>
  </figure>
}

function WebcamDataset({ onDone, selected }: { onDone: (id: string) => void; selected?: Dataset }) {
  const camera = useCamera()
  const [shots, setShots] = useState<{ blob: Blob; preview: string }[]>([])
  const [quality, setQuality] = useState<Quality>()
  const [consent, setConsent] = useState(false)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function take() {
    setBusy(true); setError('')
    try {
      const blob = await captureFrame(camera.video.current)
      const form = new FormData()
      form.append('image', blob, 'capture.jpg')
      const preview = await send<Quality>('/recognition/capture-preview', form)
      setQuality(preview)
      if (preview.accepted && preview.preview) setShots([...shots, { blob, preview: preview.preview }])
    } catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    if (selected) {
      form.set('name', selected.name)
      form.set('dataset', selected.id)
    }
    for (const shot of shots) form.append('images', shot.blob, 'capture.jpg')
    setBusy(true); setError('')
    try { onDone((await send<Dataset>('/datasets/capture', form)).id) }
    catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }

  return <form className="stack compact" onSubmit={submit}>
    {(error || camera.error) && <Notice error>{error || camera.error}</Notice>}
    <div className="filters">
      {!selected && <label className="field">Dataset name<input name="name" required maxLength={120} /></label>}
      <label className="field">Identity label<input name="identity" required maxLength={120} /></label>
    </div>
    <label className="check"><input type="checkbox" name="consent" value="true" checked={consent}
      onChange={(event) => setConsent(event.target.checked)} /><span>The person consents to storing these images for model training and evaluation.</span></label>
    <VideoPreview video={camera.video} ready={camera.ready} quality={quality} />
    {qualityHint(quality) && <Notice>{qualityHint(quality)}</Notice>}
    <div className="actions">
      {camera.ready
        ? <button type="button" className="button secondary" disabled={busy || shots.length >= 30 || !consent} onClick={take}><Camera size={17} /> Capture photo</button>
        : <button type="button" className="button secondary" disabled={!consent || camera.opening} onClick={camera.start}><Camera size={17} /> Enable camera</button>}
      <span>{shots.length} accepted</span>
      <button type="submit" className="button" disabled={busy || !consent || shots.length < 2}>Save samples</button>
    </div>
    {shots.length > 0 && <div className="sample-grid">{shots.map((shot, i) =>
      <button key={i} type="button" className="sample" title="Remove this sample" onClick={() => setShots(shots.filter((_, index) => i !== index))}>
        <img src={shot.preview} alt={`Accepted crop ${i + 1}`} /></button>)}</div>}
    {!selected && <label className="field">Provenance notes<textarea name="notes" rows={2} /></label>}
  </form>
}

function ImportForm({ onJob }: { onJob: (job: Job) => void }) {
  const [source, setSource] = useState('folder')
  const [purpose, setPurpose] = useState('training')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const data = new FormData(event.currentTarget)
    setBusy(true); setError('')
    try { onJob(await send<Job>('/datasets/import', data)) }
    catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }
  return <form className="stack compact" onSubmit={submit}>
    {error && <Notice error>{error}</Notice>}
    <label className="field">Dataset name<input name="name" required maxLength={120} /></label>
    <label className="field">Source<select name="source" value={source} onChange={(event) => {
      setSource(event.target.value); setPurpose('training')
    }}>
      <option value="folder">Local identity folders</option><option value="zip">ZIP upload</option>
      <option value="enrolled">VisiTrack enrolled faces</option><option value="kaggle">Kaggle dataset</option>
    </select></label>
    {source === 'folder' && <label className="field">Folder path<input name="folder" required placeholder="/path/to/dataset" /></label>}
    {source === 'zip' && <label className="field">Dataset ZIP<input name="archive" type="file" accept=".zip" required /></label>}
    {source === 'kaggle' && <label className="field">Kaggle dataset identifier<input name="slug" required placeholder="owner/dataset" />
      <small>Requires the Kaggle CLI and locally configured credentials.</small></label>}
    {source === 'enrolled' && <p className="muted">Uses stored crops only from active people who opted into training.</p>}
    {['folder', 'zip'].includes(source) && <label className="field">Dataset purpose
      <select name="purpose" value={purpose} onChange={(event) => setPurpose(event.target.value)}>
        <option value="training">Training and held-out evaluation</option><option value="lfw">LFW official-pairs evaluation</option>
      </select></label>}
    {purpose === 'lfw' && <label className="field">Official pairs.txt<input type="file" name="pairs" accept=".txt" required /></label>}
    <label className="field">Source and license notes<textarea name="notes" rows={3} required={source !== 'enrolled'} /></label>
    {source !== 'enrolled' && <label className="check"><input name="authorized" value="true" type="checkbox" required />
      <span>I have permission to use these images for the selected purpose.</span></label>}
    <button className="button" disabled={busy}><Plus size={16} /> {busy ? 'Uploading…' : 'Import dataset'}</button>
  </form>
}

export function Datasets({ notify }: { notify: (message: string) => void }) {
  const source = useResource<Dataset[]>('/datasets')
  const [selected, setSelected] = useState<string>()
  const data = useResource<Dataset>(selected ? `/datasets/${selected}` : null)
  const [dialog, setDialog] = useState<'import' | 'camera' | 'append' | 'delete'>()
  const [job, setJob] = useState<Job>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const current = data.data?.id === selected ? data.data : undefined

  async function preprocess() {
    setBusy(true); setError('')
    try { setJob(await send<Job>(`/datasets/${selected}/preprocess`)); notify('Preprocessing queued.') }
    catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }

  async function remove() {
    setBusy(true); setError('')
    try {
      await send(`/datasets/${selected}`, undefined, 'DELETE')
      setDialog(undefined); setSelected(undefined); source.reload(); notify('Dataset deleted.')
    } catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }

  return <Page title="Datasets" description="Organize consented samples, check alignment and inspect identity splits."
    actions={<><button className="button secondary" onClick={() => { setError(''); setDialog('camera') }}><Camera size={17} /> Webcam dataset</button>
      <button className="button" onClick={() => { setError(''); setDialog('import') }}><Plus size={17} /> Import dataset</button></>}>
    {error && <Notice error>{error}</Notice>}
    {job && <Notice>Job queued. <Link to={`/training?job=${job.id}`}>Open live job</Link> or <button className="text-button" onClick={() => {
      source.reload(); data.reload()
    }}>refresh datasets</button> after it finishes.</Notice>}
    <Card title="Dataset library">
      <State loading={source.loading && !source.data} error={source.error} empty={source.data?.length === 0 ? 'Your dataset library is empty.' : undefined}>
        <Table head={['Dataset', 'Source', 'Identities', 'Images', 'Aligned', '']}>{(source.data || []).map((dataset) =>
          <tr key={dataset.id}>
            <td className="strong">{dataset.name}</td><td><Badge>
              {dataset.source === 'folder' ? <FolderOpen size={13} /> : dataset.source === 'zip' ? <FileArchive size={13} /> : <Database size={13} />}
              {humanize(dataset.source)}
            </Badge></td><td>{dataset.identities}</td><td>{dataset.images}</td><td>{dataset.aligned}</td>
            <td><button className="button secondary small" onClick={() => { setSelected(dataset.id); setError('') }}>Inspect</button></td>
          </tr>)}</Table>
      </State>
    </Card>
    {selected && <State loading={data.loading && !current} error={data.error}>{current && <>
      <Card title={current.name} actions={<div className="actions">
        <button className="button secondary" disabled={busy} onClick={preprocess}>Preprocess</button>
        {current.source === 'webcam' && <button className="button secondary" onClick={() => setDialog('append')}>Add identity</button>}
        <button className="button danger small" onClick={() => setDialog('delete')}><Trash2 size={15} /> Delete</button>
      </div>}>
        {current.notes && <p className="muted">{current.notes}</p>}
        <div className="details-grid">
          <p><strong>Purpose</strong><br />{current.purpose === 'lfw' ? 'LFW official pairs' : 'Identity-disjoint training'}</p>
          <p><strong>Preprocessing</strong><br />{current.preprocessed ? `${current.aligned} aligned` : 'Pending'}</p>
          <p><strong>Rejected samples</strong><br />{Object.entries(current.rejected).filter(([, count]) => count).map(([reason, count]) =>
            `${count} ${humanize(reason)}`).join(', ') || 'None recorded'}</p>
          <p><strong>Dataset hash</strong><br /><code title={current.hash}>{current.hash.slice(0, 16)}</code></p>
        </div>
        {current.split_error && <Notice>{current.split_error}</Notice>}
        {current.split && <details className="report-group"><summary>Train, validation and test identity split</summary>
          <div className="details-grid">{Object.entries(current.split).map(([part, identities]) => <p key={part}><strong>{part} ({identities.length})</strong><br />
            {identities.slice(0, 20).join(', ')}{identities.length > 20 ? '…' : ''}</p>)}</div>
        </details>}
      </Card>
      <div className="two-columns">
        <Card title="Sample grid"><div className="sample-grid">{current.samples.map((sample) => <Sample key={sample.id} dataset={current.id} image={sample} />)}</div></Card>
        <Card title="Images per identity"><div className="histogram">{Object.entries(current.histogram).slice(0, 24).map(([images, count]) =>
          <div key={images}><span>{images} images</span><meter min={0} max={Math.max(...Object.values(current.histogram))} value={count} /><span>{count}</span></div>
        )}</div></Card>
      </div>
    </>}</State>}
    {dialog && <Dialog title={dialog === 'import' ? 'Import a dataset' : dialog === 'delete' ? 'Delete dataset' : 'Capture webcam samples'} onClose={() => setDialog(undefined)}>
      {dialog === 'import' && <ImportForm onJob={(queued) => { setJob(queued); setDialog(undefined); notify('Dataset import queued.') }} />}
      {(dialog === 'camera' || dialog === 'append') && <WebcamDataset selected={dialog === 'append' ? current : undefined}
        onDone={(id) => { setDialog(undefined); setSelected(id); source.reload(); data.reload(); notify('Samples saved.') }} />}
      {dialog === 'delete' && <><p>Delete {current?.name} and all its stored samples? This action is permanent.</p>
        {error && <Notice error>{error}</Notice>}<div className="actions">
          <button className="button danger" disabled={busy} onClick={remove}>Delete dataset</button>
          <button className="button secondary" onClick={() => setDialog(undefined)}>Cancel</button>
        </div></>}
    </Dialog>}
  </Page>
}

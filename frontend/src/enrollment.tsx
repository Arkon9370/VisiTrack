import { useEffect, useState } from 'react'
import { Camera, Check, ChevronRight, RotateCcw, UserRoundPlus } from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import { send, useResource, type Person, type Quality, type Result } from './api'
import { captureFrame, qualityHint, useCamera, VideoPreview } from './camera'
import { Card, Notice, Page } from './ui'

const poses = [
  ['front', 'Face forward', 'Look directly at the camera with a neutral expression.'],
  ['turn_left', 'Turn left', 'Turn your head slightly to your left.'],
  ['turn_right', 'Turn right', 'Turn your head slightly to your right.'],
  ['look_up', 'Look up', 'Lift your chin slightly.'],
  ['look_down', 'Look down', 'Lower your chin slightly.'],
  ['smile', 'Smile naturally', 'Face the camera and change your expression.'],
  ['light', 'Change the lighting', 'Move to slightly different lighting while keeping your face clearly visible.'],
]
type Shot = { blob: Blob; preview: string }
type Capture = { capture_token: string; challenge: string | null }

export function Enrollment({ notify }: { notify: (message: string) => void }) {
  const camera = useCamera()
  const [query] = useSearchParams()
  const userId = query.get('person')
  const person = useResource<Person>(userId ? `/users/${userId}` : null)
  const [name, setName] = useState('')
  const [consent, setConsent] = useState(false)
  const [retain, setRetain] = useState(false)
  const [optIn, setOptIn] = useState(false)
  const [session, setSession] = useState<Capture>()
  const [shots, setShots] = useState<Record<string, Shot>>({})
  const [position, setPosition] = useState(0)
  const [quality, setQuality] = useState<Quality>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [done, setDone] = useState<Result>()

  useEffect(() => { if (person.data) setName(person.data.display_name) }, [person.data])
  const order = session?.challenge
    ? [poses[0], ...poses.filter(([id]) => id === session.challenge), ...poses.slice(1).filter(([id]) => id !== session.challenge)]
    : poses
  const [poseKey, prompt, help] = order[position]
  const count = Object.keys(shots).length

  async function start() {
    setError('')
    setBusy(true)
    try {
      const capture = await send<Capture>('/recognition/enrollment-session')
      setSession(capture)
      await camera.start()
    } catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }

  async function capture() {
    setError('')
    setBusy(true)
    try {
      const blob = await captureFrame(camera.video.current)
      const data = new FormData()
      data.append('image', blob, 'capture.jpg')
      const check = await send<Quality>('/recognition/capture-preview', data)
      setQuality(check)
      if (!check.accepted || !check.preview) return
      const updated = { ...shots, [poseKey]: { blob, preview: check.preview } }
      setShots(updated)
      if (position < order.length - 1) setPosition(position + 1)
    } catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }

  async function save() {
    setError('')
    setBusy(true)
    try {
      const form = new FormData()
      form.append('display_name', name)
      form.append('consent', String(consent))
      form.append('store_crops', String(retain))
      form.append('training_opt_in', String(optIn && retain))
      form.append('capture_token', session?.capture_token || '')
      if (userId) form.append('user_id', userId)
      for (const [key] of order) if (shots[key]) form.append('images', shots[key].blob, `${key}.jpg`)
      const result = await send<Result>('/recognition/register', form)
      setDone(result)
      notify(result.message || 'Enrollment saved.')
      const stream = camera.video.current?.srcObject as MediaStream | null
      stream?.getTracks().forEach((track) => track.stop())
    } catch (err) { setError((err as Error).message) }
    finally { setBusy(false) }
  }

  if (done) return <Page title="Enrollment complete"><Card>
    <div className="success-inline"><Check size={26} /><div><h2>{done.display_name}</h2><p>{done.message}</p></div></div>
    <div className="actions spaced"><Link className="button" to="/kiosk">Open kiosk</Link><Link className="button secondary" to="/people">View people</Link></div>
  </Card></Page>

  return <Page title={userId ? 'Re-enroll person' : 'Enroll person'} description="Guide the person through seven camera views.">
    {(error || camera.error || person.error) && <Notice error>{error || camera.error || person.error}</Notice>}
    <div className="enroll-layout">
      <Card title="Camera capture">
        <VideoPreview video={camera.video} ready={camera.ready} quality={quality} />
        <div className="capture-prompt">
          <div><strong>{camera.ready ? prompt : 'Set up the camera'}</strong>
            <p>{qualityHint(quality) || (camera.ready ? help : 'Get consent, then enable the camera.')}</p></div>
          {camera.ready
            ? <button className="button" onClick={capture} disabled={busy}><Camera size={18} /> Capture photo</button>
            : <button className="button" onClick={start} disabled={busy || !consent}><Camera size={18} /> Enable camera</button>}
        </div>
        <div className="capture-grid" aria-label="Enrollment photos">{order.map(([key, title], index) =>
          <button type="button" key={key} className={'capture-tile' + (index === position ? ' current' : '')}
            aria-label={shots[key] ? `Retake ${title}` : title}
            onClick={() => { setPosition(index); setQuality(undefined) }} disabled={!shots[key] && index !== position}>
            {shots[key] ? <img src={shots[key].preview} alt="" /> : <span className="shot-number">{index + 1}</span>}
            <span>{title}</span>
          </button>)}</div>
        {camera.ready && count < poses.length && <p className="muted">{count} of {poses.length} photos accepted</p>}
      </Card>
      <div className="stack">
        <Card title="Person and consent">
          <div className="stack compact">
            <label className="field">Full name<input value={name} onChange={(event) => setName(event.target.value)} placeholder="e.g. Sam Rivera" maxLength={120} /></label>
            <label className="check"><input type="checkbox" checked={consent} onChange={(event) => setConsent(event.target.checked)} />
              <span>The person consents to face recognition for attendance.</span></label>
            <label className="check"><input type="checkbox" checked={retain} onChange={(event) => {
              setRetain(event.target.checked)
              if (!event.target.checked) setOptIn(false)
            }} /><span>Keep face crops so the person can move to a new model.</span></label>
            <label className="check"><input type="checkbox" checked={optIn} disabled={!retain} onChange={(event) => setOptIn(event.target.checked)} />
              <span>The person also consents to using those crops in training datasets.</span></label>
          </div>
        </Card>
        <Card title="Finish enrollment">
          <p className="muted">Review the crops and select any photo to retake it.</p>
          <div className="actions">
            <button className="button" onClick={save} disabled={busy || count < poses.length || !name.trim() || !consent}>
              <UserRoundPlus size={17} /> Save enrollment <ChevronRight size={15} />
            </button>
            {count > 0 && <button className="button secondary" onClick={() => {
              setShots({}); setPosition(0); setQuality(undefined)
            }}><RotateCcw size={16} /> Start over</button>}
          </div>
        </Card>
      </div>
    </div>
  </Page>
}
